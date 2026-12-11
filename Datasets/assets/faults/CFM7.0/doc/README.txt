-----------------------------------------------------------------------------------------------------------------------
2024-08-16
Version 7.0 of the Statewide California Earthquake Center (SCEC) Community Fault Model (CFM)
-----------------------------------------------------------------------------------------------------------------------
INTRODUCTION
-----------------------------------------------------------------------------------------------------------------------
The CFM7.0_Metadata.xlxs file contains the CFM 7.0 metadata, which is divided into separate sheets for each of the 
CFM 7.0 submodels. Like previous releases, the CFM 7.0 contains three fully-documented sub models: preferred, ruptures,
and alternatives. In total, CFM 7.0 comprises the following components: 

1) CFM 7.0 Preferred: A set of 556 fault objects that constitute the preferred set of active faults. These faults have
attained preferred status based on past community evaluations or are new representations.

2) CFM 7.0 Ruptures: A set of 13 fault objects assembled from the CFM 7.0 preferred model that ruptured during selected
significant historic events. These are not earthquake source models, but are representations of the entire fault 
surfaces where a significant historic rupture occurred. This model is intended to indicate which CFM fault objects 
were involved with selected significant historic ruptures.

3) CFM 7.0 Alternatives: A set of 39 alternative representations where structural differences have been proposed that
could potentially significantly impact fault mechanics and associated seismic hazards. These alternative 
representations were selected based on community rankings following a comprehensive evaluation of the CFM that took 
place in May of 2022.

Including all sub models, the CFM 7.0 incorporates 608 fully-documented fault objects. If you use the CFM, we would
appreciate you citing both Plesch et al. (2007) and the DOI where the archive is stored.See the README.txt file in the root directory of the archive for more information on these models.


-----------------------------------------------------------------------------------------------------------------------
DESCRIPTION OF METADATA COLUMNS
-----------------------------------------------------------------------------------------------------------------------
Here, we provide descriptions of the columns in the metadata spreadsheet. These same columns are used in the 
preferred, ruptures, and alternative model sheets. Note that some columns differ from our past releases as some columns
were no longer updated and are therefore unnecessary.

CFM Fault Object Name
   This is the CFM object name. All object names use a hierarchical naming scheme and are consistently formatted to
   facilitate users that write scripts to automate CFM tasks. All object names have 5 parts separated by dashes.
   For example:

     1    2    3         4           5
   SAFS-SAFZ-PARK-San_Andreas_fault-CFM4

      1 - Fault Area/Major Fault System
      2 - Fault Zone/Region
      3 - Fault Section
      4 - Fault Name
      5 - CFM Version of Last Update. For ruptures and alternatives, the object name will end in RUP6 or ALT6 to
	      Indicate when these versions became rupture or alternative model objects or were updated.
   
Source/Author
   The group or person that created the surface.
   
Last Update
   The CFM version when the surface was last significantly modified or changed to be preferred/alternative
   
Avg Strike, Avg Dip
   The avg strike and dip is determined (in the native mesh) by calculating each triangle's unit normal vector, and 
   then weighting by surface area of the triangle. The total weighted normal vector is then used to calculate the 
   strike and dip. Strike is generally reported using the right hand rule, but occasionally along nearly vertical 
   faults, the strike direction can flip by 180 degrees due to small variations in dip. In these cases, we correct
   for these 180 degree changes in strike, so the strike direction is consistent along the fault. For some faults
   with multiple segments or complex geometry, the weighted average strike and dip may not be useful.
   
Area [km^2]
   The total surface area of the native mesh fault object in km^2.
   
Exposure
   The column states whether a fault is "blind" or "surface" breaching. Only faults that are completely blind are 
   reported as blind.
   
Slip Sense
   The slip sense is based on published literature where possible, but when no clear data is available, we base the 
   expected sense of slip based on the orientation of the fault surface. In general we label E-W trending faults as 
   reverse slip, NE/SW trending faults as left-lateral and NW/SE trending faults as right-lateral. Therefore, the 
   slip sense category is only meant as a very general approximation of what is likely more complex in reality.
   
   Slip Sense Examples:
      rlss - right-lateral strike-slip
	  llss - left-lateral strike-slip
	     n - normal
		 r - reverse/thrust
	  orlr - oblique right-lateral reverse
	  ollr - oblique left-lateral reverse
      orln - oblique right-lateral normal
	  olln - oblique left-lateral normal

ID Comments
   Notes about when the CFM team has put in a request to the USGS for a new QFault ID.

USGS ID
   The USGS QFaults ID.
   
Fault Strand/Model Description
   Any additional information, if needed, about the fault object.

References					
   References include only primary sources that help define fault traces and/or subsurface geometries, as well as 
   subsequent studies that have built upon and modified these representations. In many cases, initial 3D fault 
   representations were generated by the CFM development team. In these cases, we generally list the primary sources 
   for data used for subsurface control, and SCEC abstracts that presented these new 3D representations. This 
   reference list should not be considered as a comprehensive set of references describing other aspects of southern
   California fault systems. If you notice missing or incomplete references, please forward these or other inquiries
   to the CFM developers by emailing scec-cfm-l@usc.edu.
 
