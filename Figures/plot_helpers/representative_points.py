"""Reproduce Supplementary Figure S20, the six-catalog representative-point atlas.

Read learned points from the archived Seis-DeepSTPP checkpoints, invert the
saved spatial normalization and catalog projection, and overlay the points
with training/test earthquakes and fault traces. Validate archive alignment,
checkpoint parameters, coordinate round trips, and map frames, then save
the figure as PDF and PNG.
"""

import gc
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
from scipy.optimize import least_squares
from shapely.geometry import Point, Polygon

from SeisDeepSTPP_next_event.layers import MLPDecoder, TransformerEncoder

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "Figures/outputs"
NEXT_EVENT_DIR = PROJECT_ROOT / "SeisDeepSTPP_next_event"
ARCHIVE = NEXT_EVENT_DIR / "results_for_reproduction"
RESULT_SET = "ghost_trigger_time_mag_new_reproduce"
PARAMS_DIR = ARCHIVE / "params" / RESULT_SET
CHECKPOINT_DIR = ARCHIVE / "checkpoints/ghost_trigger_t_m_s_new_reproduce"
LL_DIR = ARCHIVE / "loglikelihood" / RESULT_SET
FAULT_PATH = PROJECT_ROOT / "Datasets/assets/faults/CFM7.0/obj/preferred/traces/shp/CFM7.0_traces.shp"

OUTPUT_STEM = 'Fig_S20_representative_points_distribution'
ORDER = ['Simulated', 'ComCat', 'SCEDC', 'SanJac', 'WHITE', 'SaltonSea']
VERIFY_CHECKPOINT = True
REPRESENTATIVE_SIZE = 2.4
REPRESENTATIVE_ALPHA = 0.55
TRAIN_SIZE = 0.35
TRAIN_ALPHA = 0.14
TEST_SIZE = 0.75
FIGSIZE_MM = (180, 145)
COLORS = dict(representative='#B65A4A', test='#93918C', train='#6E92AB', fault='#A8A39B',
                  boundary='#7B7772', sequence_edge='#9D7A35')

META = {
    'Simulated': dict(display='Synthetic', prefix='Simulated', magnitude='20', length=1000,
                      catalog='Datasets/ETAS_simulated/data/preprocessed_catalog/ETAS_simulated.csv',
                      mc=2., start='2000-01-01', end='2020-12-31', bounds=(-125.9,-112.6,31.,43.5),
                      boundary='Datasets/ETAS_simulated/data/california_shape.npy', episodes=[]),
    'ComCat': dict(display='ComCat', prefix='ComCat', magnitude='25', length=1000,
                   catalog='Datasets/Comcat/data/Preprocessed_catalog/ComCat_catalog.csv',
                   mc=2.5, start='2014-01-01', end='2020-01-17', bounds=(-125.9,-112.6,31.,43.5),
                   boundary='Datasets/Comcat/data/california_shape.npy',
                   episodes=[dict(label='2019 Ridgecrest earthquakes', window=(6146,7574),
                                  mainshocks=[6146,6452], radius=120., label_xy=(-124.6,35.1), kind='sequence')]),
    'SCEDC': dict(display='SCEDC', prefix='SCEDC', magnitude='25', length=1000,
                  catalog='Datasets/SCEDC/data/processed_catalog/SCEDC_catalog_M25.csv',
                  mc=2.5, start='2014-01-01', end='2020-01-01', bounds=(-122.,-114.,32.,37.),
                  episodes=[dict(label='2019 Ridgecrest earthquakes', window=(2084,3350),
                                 mainshocks=[2084,2388], radius=120., label_xy=(-121.4,36.6), kind='sequence')]),
    'SanJac': dict(display='SanJac', prefix='SanJac', magnitude='10', length=500,
                   catalog='Datasets/QTM/SanJac_catalog.csv',
                   mc=1., start='2016-01-01', end='2018-01-01', bounds=(-117.,-116.,33.,34.),
                   episodes=[dict(label='2016 Borrego Springs earthquake', window=(688,937),
                                  mainshocks=[688], radius=35., label_xy=(-116.96,33.14), kind='sequence')]),
    'WHITE': dict(display='WHITE', prefix='White', magnitude='06', length=1000,
                  catalog='Datasets/WHITE/WHITE_catalog.csv',
                  mc=.6, start='2017-01-01', end='2021-01-01', bounds=None,
                  boundary='Datasets/WHITE/WHITE_shape.npy',
                  episodes=[dict(label='2018 Cahuilla\nswarm activation', window=(9118,13518),
                                 mainshocks=[], center=(-116.77818,33.49477), radius=5.,
                                 label_xy=(-117.10,33.23), kind='swarm'),
                            dict(label='2020 Anza earthquake', window=(19472,20688),
                                 mainshocks=[19472], radius=35., label_xy=(-116.69,33.85), kind='sequence')]),
    'SaltonSea': dict(display='SaltonSea', prefix='SaltonSea', magnitude='10', length=500,
                      catalog='Datasets/QTM/SaltonSea_catalog.csv',
                      mc=1., start='2016-01-01', end='2018-01-01', bounds=(-116.,-115.,32.5,33.3),
                      episodes=[dict(label='2017 Brawley swarm', window=(2209,2807),
                                     mainshocks=[], center=(-115.5504,32.96936), radius=5.,
                                     label_xy=(-115.97,33.20), kind='swarm')]),
}


def _inverse_projection(catalog):
    # Fit the same spherical AEQD projection used in catalog preprocessing.
    sample = catalog.iloc[np.linspace(0,len(catalog)-1,150,dtype=int)]
    expected = sample[['x','y']].to_numpy(float)
    def project(center):
        phi0,lon0 = np.deg2rad(center)
        phi = np.deg2rad(sample.latitude.to_numpy())
        dl = np.deg2rad(sample.longitude.to_numpy())-lon0
        angle = np.arccos(np.clip(np.sin(phi0)*np.sin(phi)+np.cos(phi0)*np.cos(phi)*np.cos(dl),-1,1))
        azimuth = np.arctan2(np.sin(dl),np.cos(phi0)*np.tan(phi)-np.sin(phi0)*np.cos(dl))
        return np.column_stack([6371*angle*np.cos(azimuth),6371*angle*np.sin(azimuth)])
    fit = least_squares(lambda center:(project(center)-expected).ravel(),
                        [sample.latitude.mean(),sample.longitude.mean()])
    error = float(np.max(np.abs(project(fit.x)-expected)))
    if not fit.success or error>1e-4:
        raise ValueError(f'Catalog projection could not be verified: {error:g} km')
    def inverse(xy):
        phi0,lon0 = np.deg2rad(fit.x)
        north,east = np.asarray(xy,float).T
        radius = np.hypot(north,east)
        angle = radius/6371
        safe = np.maximum(radius,1e-12)
        phi = np.arcsin(np.clip(np.cos(angle)*np.sin(phi0)+north*np.sin(angle)*np.cos(phi0)/safe,-1,1))
        lon = lon0+np.arctan2(east*np.sin(angle),safe*np.cos(phi0)*np.cos(angle)-north*np.sin(phi0)*np.sin(angle))
        return np.column_stack([np.rad2deg(lon),np.rad2deg(phi)])
    if not np.allclose(inverse(expected),sample[['longitude','latitude']].to_numpy(),atol=1e-6):
        raise ValueError('Inverse projection round-trip failed')
    return inverse,fit.x,error


def _check_weights(state,params,full,targets,length,bias,scale):
    # Verify checkpoint identity against exported real-source parameters, not its filename alone.
    encoder_state = {key[4:]:value for key,value in state.items() if key.startswith('enc.')}
    layer_indices = {int(key.split('.')[2]) for key in encoder_state if key.startswith('transformer_encoder.layers.')}
    encoder = TransformerEncoder(emb_dim=encoder_state['encoder.weight'].shape[0],
                                 seq_len=length,z_dim=encoder_state['decoder.weight'].shape[0]//2,
                                 num_head=2,enc_hid_dim=encoder_state['transformer_encoder.layers.0.linear1.weight'].shape[0],
                                 enc_n_layers=len(layer_indices),dropout=0.,magnitude=True)
    encoder.load_state_dict(encoder_state,strict=True)
    encoder.eval()
    row = min(100,len(targets)-1)
    absolute = int(targets[row])
    history = full.iloc[absolute-length:absolute]
    delta = full.time.diff().dt.total_seconds().to_numpy()/86400
    features = np.column_stack([history.x,history.y,history.magnitude,delta[absolute-length:absolute]])
    x = ((torch.tensor(features,dtype=torch.float32)-torch.tensor(bias,dtype=torch.float32))
         /torch.tensor(scale,dtype=torch.float32))[None]
    error = 0.
    with torch.no_grad():
        z,_ = encoder.encode(x)
        for key,exported in [('k_dec','k_real'),('rho_dec','rho_real')]:
            weights = {name[len(key)+1:]:value for name,value in state.items() if name.startswith(key+'.')}
            n_linear = sum(name.endswith('.weight') for name in weights)
            decoder = MLPDecoder(1,z_dim=z.shape[-1],dec_hid_dim=weights['net.0.weight'].shape[0],
                                 dec_n_layers=n_linear-1,softplus=True)
            decoder.load_state_dict(weights,strict=True)
            observed = decoder.decode(z)[0,:,0].numpy()
            expected = params[exported][row].copy()
            relative = float(np.max(np.abs(observed-expected)/np.maximum(np.abs(expected),1e-10)))
            np.testing.assert_allclose(observed,expected,rtol=1e-4,atol=2e-4,
                                       err_msg=f'Checkpoint mismatch: {exported}')
            error = max(error,relative)
    return error


def _load_catalog(name):
    meta = META[name]
    filename = f"{meta['prefix']}_M{meta['magnitude']}_deepstppmag2_ll_values_len{meta['length']}_power_law_power_law_mu_kde_deep_1554"
    parameter_path = PARAMS_DIR/(filename+'_test.npz')
    checkpoint_path = CHECKPOINT_DIR/(filename+'_latest_best.pt')
    ll_path = LL_DIR/(filename+'_test.npz')
    full = pd.read_csv(PROJECT_ROOT/meta['catalog'])
    full['time'] = pd.to_datetime(full.time,format='mixed')
    full = full[full.magnitude>=meta['mc']].sort_values('time').reset_index(drop=True)
    targets = np.flatnonzero((full.time>=meta['start'])&(full.time<meta['end']))
    test = full.iloc[targets].reset_index(drop=True)
    config_path = NEXT_EVENT_DIR / "configs/ghost_use" / f"{meta['prefix']}_M{meta['magnitude']}_{meta['length']}_1554_power_power_kdedeep_mag2.yaml"
    with config_path.open() as stream:
        split=yaml.safe_load(stream)['catalog']
    train_start=pd.Timestamp(split['train_nll_start'])
    train_end=pd.Timestamp(split['val_nll_start'])
    if pd.Timestamp(split['test_nll_start'])!=pd.Timestamp(meta['start']):
        raise ValueError(f'{name}: configured test split disagrees with atlas')
    train=full[(full.time>=train_start)&(full.time<train_end)].copy()
    if train.empty or not train_end<=pd.Timestamp(meta['start']):
        raise ValueError(f'{name}: invalid training split')
    with np.load(ll_path) as ll:
        if len(ll['event_id'])!=len(test) or not np.array_equal(ll['event_id'],np.arange(len(test))):
            raise ValueError(f'{name}: LL/test alignment failed')
    checkpoint = torch.load(checkpoint_path,map_location='cpu',weights_only=False)
    state = checkpoint['model']
    if 'ghost' not in state or state['ghost'].shape[0]==0:
        raise ValueError(f'{name}: checkpoint has no representative points')
    with np.load(parameter_path) as params:
        length = int(params['seq_len'][0])
        if length!=meta['length'] or not np.array_equal(params['event_id'],np.arange(len(test))):
            raise ValueError(f'{name}: parameter/test alignment failed')
        bias = np.asarray(params['bias'],np.float32)
        saved_scale = np.asarray(params['scales'],np.float32)
        rows = np.unique([0,len(test)//2,len(test)-1])
        saved_history = params['his_location'][rows].copy()
        candidates = [saved_scale-bias,saved_scale]
        errors = []
        for candidate in candidates:
            expected = np.stack([(full.iloc[targets[row]-length:targets[row]][['x','y']].to_numpy()-bias[:2])
                                 /candidate[:2] for row in rows])
            errors.append(float(np.max(np.abs(expected-saved_history))))
        chosen = int(np.argmin(errors))
        if errors[chosen]>3e-6:
            raise ValueError(f'{name}: saved history cannot be aligned to catalog: {errors}')
        scale = candidates[chosen]
        checkpoint_error = _check_weights(state,params,full,targets,length,bias,scale) if VERIFY_CHECKPOINT else None
    normalized_ghost=state['ghost'].detach().numpy().copy()
    inverse,center,projection_error = _inverse_projection(full)
    ghost_xy = state['ghost'].detach().numpy()*scale[:2]+bias[:2]
    lonlat = inverse(ghost_xy)
    if not np.all(np.isfinite(lonlat)):
        raise ValueError(f'{name}: non-finite representative coordinates')
    representatives = pd.DataFrame(dict(longitude=lonlat[:,0],latitude=lonlat[:,1],
                                        representative_id=np.arange(len(lonlat)),x=ghost_xy[:,0],y=ghost_xy[:,1]))
    boundary = None
    if meta.get('boundary'):
        raw = np.asarray(np.load(PROJECT_ROOT/meta['boundary']),float)
        boundary = raw[:,[1,0]]
        if not np.allclose(boundary[0], boundary[-1]):
            boundary = np.vstack([boundary, boundary[0]])
    bounds = meta['bounds']
    if bounds is None:
        xy = np.vstack([test[['longitude','latitude']].to_numpy(),boundary])
        low,high = xy.min(axis=0),xy.max(axis=0)
        pad = (high-low)*.035
        bounds=(low[0]-pad[0],high[0]+pad[0],low[1]-pad[1],high[1]+pad[1])
    audit = dict(catalog=name,test_events=len(test),representative_points=len(representatives),history_length=length,
                 checkpoint=str(checkpoint_path),parameters=str(parameter_path),loglikelihood=str(ll_path),
                 checkpoint_epoch=int(checkpoint['epoch']),normalization='max-minus-min' if chosen==0 else 'saved range',
                 history_coordinate_max_error=errors[chosen],checkpoint_parameter_max_relative_error=checkpoint_error,
                 projection_center_lat_lon=center.tolist(),projection_max_error_km=projection_error)
    audit['training_events']=len(train)
    audit['training_interval']=[str(train_start),str(train_end)]
    audit['split_config']=str(config_path)
    if boundary is not None:
        polygon=Polygon(boundary)
    else:
        x0,x1,y0,y1=meta['bounds']
        polygon=Polygon([(x0,y0),(x1,y0),(x1,y1),(x0,y1)])
    outside=np.array([not polygon.covers(Point(x,y)) for x,y in lonlat])
    audit['outside_study_area']=int(outside.sum())
    audit['outside_normalized_unit_square']=int(np.any((normalized_ghost<0)|(normalized_ghost>1),axis=1).sum())
    audit['outside_point_boundary_distance_km']=dict(
        median=float(np.median([polygon.exterior.distance(Point(x,y))*111 for x,y in lonlat[outside]])) if outside.any() else 0.,
        note='Approximate degree-distance diagnostic only, not geodesic')
    print(f"{name}: {outside.sum()}/{len(outside)} representative points outside study area; "
          f"{audit['outside_normalized_unit_square']} outside normalized [0,1]^2",flush=True)
    print(f"{name}: {len(test):,} test events, {len(representatives):,} representative points, L={length}; "
          f"history/coordinate and checkpoint-parameter checks passed",flush=True)
    del state, checkpoint, full
    gc.collect()
    return dict(name=name,meta=meta,test=test,train=train,representatives=representatives,bounds=bounds,boundary=boundary,audit=audit)


def _draw_mainshocks(ax,bundle):
    test=bundle['test']
    annotations=[]
    for episode in bundle['meta']['episodes']:
        shocks=episode['mainshocks']
        if not shocks:
            continue
        anchor=max(shocks,key=lambda i:test.magnitude[i])
        center=(test.longitude[anchor],test.latitude[anchor])
        ax.annotate(episode['label'],xy=center,xytext=episode['label_xy'],
                    fontsize=7.0,color=COLORS['sequence_edge'],ha='left',va='center',
                    arrowprops=dict(arrowstyle='-',color=COLORS['sequence_edge'],lw=.55,shrinkA=3,shrinkB=5),
                    bbox=dict(facecolor='white',edgecolor='none',alpha=.86,pad=1),zorder=7)
        for i in shocks:
            ax.scatter(test.longitude[i],test.latitude[i],marker='*',s=37,
                       facecolor='#F2DEAB',edgecolor='#5B5145',linewidth=.6,zorder=8)
        annotations.append(dict(label=episode['label'],test_indices=shocks))
    return annotations


def plot_representative_points():
    """Validate the representative-point coordinates and save the paper atlas."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    original_threads=torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        with torch.random.fork_rng(devices=[]):
            bundles=[_load_catalog(name) for name in ORDER]
    finally:
        torch.set_num_threads(original_threads)
    faults=gpd.read_file(FAULT_PATH).to_crs(4326)
    style={'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'mathtext.fontset':'stix',
           'font.size':8,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,
           'axes.linewidth':.6,'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white'}
    with mpl.rc_context():
        mpl.rcdefaults()
        mpl.rcParams.update(style)
        fig,axes=plt.subplots(2,3,figsize=tuple(np.array(FIGSIZE_MM)/25.4),dpi=150)
        fig.subplots_adjust(left=.075,right=.985,bottom=.18,top=.91,hspace=.42,wspace=.36)
        for index,(ax,bundle) in enumerate(zip(axes.flat,bundles)):
            name = bundle['name']
            test, train = bundle['test'], bundle['train']
            rep = bundle['representatives']
            # Data-driven limits include every learned location, not a clipped study area.
            xy=np.vstack([train[['longitude','latitude']].to_numpy(),test[['longitude','latitude']].to_numpy(),rep[['longitude','latitude']].to_numpy()])
            if bundle['boundary'] is not None:
                xy=np.vstack([xy,bundle['boundary']])
            lower,upper=xy.min(axis=0),xy.max(axis=0)
            pad=(upper-lower)*.025
            xmin, ymin = lower - pad
            xmax, ymax = upper + pad
            cropped=faults.cx[xmin:xmax,ymin:ymax]
            segments=[]
            for geom in cropped.geometry:
                if geom is None:
                    continue
                lines=list(geom.geoms) if geom.geom_type=='MultiLineString' else [geom]
                segments.extend(np.asarray(line.coords)[:,:2] for line in lines if line.geom_type=='LineString')
            if segments and name!='Simulated':
                ax.add_collection(LineCollection(segments,colors=COLORS['fault'],linewidths=.42,alpha=.85,zorder=3))
            ax.scatter(train.longitude,train.latitude,s=TRAIN_SIZE,color=COLORS['train'],
                       alpha=TRAIN_ALPHA,linewidths=0,rasterized=True,zorder=1)
            ax.scatter(test.longitude,test.latitude,s=TEST_SIZE,color=COLORS['test'],
                       alpha=.24,linewidths=0,rasterized=True,zorder=2)
            if bundle['boundary'] is not None:
                boundary = bundle['boundary']
                ax.plot(boundary[:,0],boundary[:,1],color=COLORS['boundary'],lw=.55,alpha=.75,zorder=3)
            regions=_draw_mainshocks(ax,bundle)
            ax.scatter(rep.longitude,rep.latitude,marker='D',s=REPRESENTATIVE_SIZE,
                       facecolor=COLORS['representative'],edgecolor='none',linewidth=0,
                       alpha=REPRESENTATIVE_ALPHA,zorder=4)
            if name=='Simulated':
                i=int(test.magnitude.idxmax())
                ax.scatter(test.longitude[i],test.latitude[i],marker='*',s=37,
                           facecolor='#F2DEAB',edgecolor='#5B5145',lw=.6,zorder=8)
                ax.annotate(f"Largest synthetic event\n$M{test.magnitude[i]:.2f}$",
                            (test.longitude[i],test.latitude[i]),xytext=(-125.2,33.0),
                            fontsize=7,color=COLORS['sequence_edge'],ha='left',va='center',
                            arrowprops=dict(arrowstyle='-',lw=.55,color=COLORS['sequence_edge']),
                            bbox=dict(facecolor='white',edgecolor='none',alpha=.86,pad=1),zorder=7)
            # Fit equal-size frames without stretching: expand coordinate limits only as needed.
            cosine=np.cos(np.deg2rad((ymin+ymax)/2))
            box=ax.get_position()
            panel_ratio=(box.width*fig.get_figwidth())/(box.height*fig.get_figheight())
            target_xspan=(ymax-ymin)*panel_ratio/cosine
            if target_xspan>xmax-xmin:
                midpoint=(xmin+xmax)/2
                xmin,xmax=midpoint-target_xspan/2,midpoint+target_xspan/2
            else:
                midpoint=(ymin+ymax)/2
                span=(xmax-xmin)*cosine/panel_ratio
                ymin,ymax=midpoint-span/2,midpoint+span/2
            ax.set_xlim(xmin,xmax)
            ax.set_ylim(ymin,ymax)
            ax.set_aspect(1/cosine,adjustable='box')
            ax.set_anchor('C')
            large=(xmax-xmin)>3
            ax.xaxis.set_major_locator(MaxNLocator(3,min_n_ticks=3,integer=large,steps=[1,2,5,10]))
            ax.yaxis.set_major_locator(MaxNLocator(3,min_n_ticks=3,integer=large,steps=[1,2,5,10]))
            digits=0 if xmax-xmin>3 else 2
            ax.xaxis.set_major_formatter(FormatStrFormatter('%.'+str(digits)+'f'))
            ax.yaxis.set_major_formatter(FormatStrFormatter('%.'+str(digits)+'f'))
            ax.set_xlabel('Longitude')
            ax.set_ylabel('Latitude')
            ax.grid(color='#E7E3DE',lw=.35,alpha=.65,zorder=-1)
            ax.spines[['top','right']].set_visible(False)
            ax.tick_params(length=2.8,width=.6,pad=2)
            ax.set_title(bundle['meta']['display'],loc='left',fontweight='bold',fontsize=9,pad=8)
            ax.text(-.13,1.055,chr(ord('a')+index),transform=ax.transAxes,
                    fontweight='bold',fontsize=10,ha='left',va='bottom')
            ax.text(.035,.035,f"$n_{{R}}={len(rep):,}$",transform=ax.transAxes,
                    fontsize=8,ha='left',va='bottom',color='#55504A',zorder=9,
                    bbox=dict(facecolor='white',edgecolor='none',alpha=.82,pad=1.8))
            bundle['audit']['sequence_contexts']=regions
        handles=[Line2D([],[],marker='D',linestyle='none',markerfacecolor=COLORS['representative'],
                        markeredgecolor='none',alpha=REPRESENTATIVE_ALPHA,markersize=2.8,label='Representative points'),
                 Line2D([],[],marker='o',linestyle='none',color=COLORS['train'],alpha=.5,
                        markersize=2.3,label='Training set'),
                 Line2D([],[],marker='o',linestyle='none',color=COLORS['test'],alpha=.5,
                        markersize=2.3,label='Test set')]
        fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.52,.045),ncol=3,
                   frameon=False,fontsize=8,columnspacing=2.0,handlelength=1.2,handletextpad=.55)
        fig.canvas.draw()
        widths=np.array([ax.get_position().width*fig.get_figwidth()*25.4 for ax in axes.flat])
        heights=np.array([ax.get_position().height*fig.get_figheight()*25.4 for ax in axes.flat])
        if np.ptp(widths)>.01 or np.ptp(heights)>.01:
            raise ValueError('Panel dimensions must match in both directions')
        print(f'All six panels: {widths[0]:.3f} x {heights[0]:.3f} mm',flush=True)
        for ax,bundle in zip(axes.flat,bundles):
            rep = bundle['representatives']
            xlim, ylim = ax.get_xlim(), ax.get_ylim()
            visible=rep.longitude.between(*xlim)&rep.latitude.between(*ylim)
            bundle['audit']['visible_representatives']=int(visible.sum())
            bundle['audit']['plot_limits']=[*xlim,*ylim]
            box=ax.get_position()
            bundle['audit']['map_width_mm']=box.width*fig.get_figwidth()*25.4
            bundle['audit']['map_height_mm']=box.height*fig.get_figheight()*25.4
            bundle['audit']['layout']='two rows x three columns; equal-size frames with latitude-corrected geographic aspect'
            expected_ratio=(xlim[1]-xlim[0])*np.cos(np.deg2rad(np.mean(ylim)))/(ylim[1]-ylim[0])
            bundle['audit']['horizontal_display_stretch_relative_to_geographic_aspect']=(bundle['audit']['map_width_mm']/bundle['audit']['map_height_mm'])/expected_ratio
            np.testing.assert_allclose(bundle['audit']['horizontal_display_stretch_relative_to_geographic_aspect'],1.,rtol=1e-10)
            if not visible.all():
                raise ValueError(f"{bundle['name']}: expand map bounds to include {(~visible).sum()} representative points")
        output=OUTPUT_DIR/OUTPUT_STEM
        fig.savefig(output.with_suffix('.pdf'),dpi=600,bbox_inches='tight')
        fig.savefig(output.with_suffix('.png'),dpi=300,bbox_inches='tight')
        plt.close(fig)
    print(f"Saved representative-point atlas: {output.with_suffix('.pdf')}")
    return output.with_suffix('.png')
