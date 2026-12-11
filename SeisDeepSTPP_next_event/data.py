# stpp_transformer/data.py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from copy import deepcopy

class SlidingWindowWrapper(Dataset):
    """
    Wrap data of a spatiotemporal point process
    """
    def __init__(
            self,
            events,
            lookback = 20,
            lookahead = 1,
            normalized=True,
            roll =True,
            min = None,
            max = None,
            device = torch.device("cuda:0")
    ):
        """
        Take a batch of sequences, applying sliding window to each of it to create a
        fixed length dataset.
        
        st_X: torch.tensor, [N, lookback,3/4], where 3/4 indicates without and with magnitude
        st_Y: torch.tensor, [N, lookahead,3]

        :param events: a list of sequences of np shape [N, 3] or [N,4] if magnitude was been added, time is the first dimension
        :param roll: whether to roll the time to the last dimension
        """
        self.events_cum = events
        self.events = deepcopy(self.events_cum)

        # calculate the delat t of events: for example: [1,2,2.5,3,6] -> [1,1,1.5,0.5,3]
        for i, event in enumerate(self.events): 
            self.events[i][:,0] = np.diff(event[:,0], axis=0, prepend=0) 

        if roll: # move the time to the last dimension 
            self.events_cum = [np.roll(event,-1,-1) for event in self.events_cum]
            self.events = [np.roll(event,-1,-1) for event in self.events]

        self.st_X = []
        self.st_Y = []
        self.st_X_cum = []
        self.st_Y_cum = []
        self.indices = []

        if normalized and (min is None or max is None):
            # Obtain the max and min values of each column（latitude,longitude,mag,time）
            temp = np.vstack(self.events)
            self.min =torch.tensor(np.min(temp,0)).float().to(device) 
            self.max =torch.tensor(np.max(temp,0)).float().to(device)
        elif normalized:
            # Obtain the max and min from inputs directly(enforce same scaling for train/val/test)
            self.min = min
            self.max = max

        # Generate the sequences dataset with st_x = [20,3/4] st_y=[20,1], similar to_cum
        for event_i, (event, event_cum) in enumerate(zip(self.events, self.events_cum)):
            for i in range(lookback, len(event) + 1 -lookahead):
                self.st_X_cum.append(event_cum[i - lookback : i])
                self.st_Y_cum.append(event_cum[i : i + lookahead])
                
                self.st_X.append(event[i - lookback : i])
                self.st_Y.append(event[i : i + lookahead])

                self.indices.append((event_i, i))

        self.st_X = torch.tensor(np.stack(self.st_X)).float().to(device) #stack about 40000 sequences with len 20 and 4 feature, [40000,20,3]
        self.st_Y = torch.tensor(np.stack(self.st_Y)).float().to(device) #[40000,1,4]

        self.st_X_cum = torch.tensor(np.stack(self.st_X_cum)).float().to(device) 
        self.st_Y_cum = torch.tensor(np.stack(self.st_Y_cum)).float().to(device)

        if normalized:
            def scale(st):
                return (st - self.min) / (self.max - self.min)
            
            self.st_X = scale(self.st_X)
            self.st_Y = scale(self.st_Y)
    
    def __len__(self):
        return len(self.st_X)
    
    def __getitem__(self, idx):
        """
        :return:
            - normalized sequence diff
            - un-normalized original sequence
            - sequence cum

        Annotation:
        The processed training, validation, and test data have the following shapes:

        * `st_x`: `[N, 20, 3]`
        * `st_y`: `[N, 1, 3]`
        * `st_x_cum`: `[N, 20, 3]`
        * `st_y_cum`: `[N, 1, 3]`
        * `indices`: `[N, 2]`

        Here, `st_x` and `st_y` contain the time intervals relative to the immediately preceding event. The time intervals have been normalized as described in the comments above.

        `st_x_cum` and `st_y_cum` contain the cumulative time in days relative to the first event.
        """

        return self.st_X[idx], self.st_Y[idx], self.st_X_cum[idx], self.st_Y_cum[idx], self.indices[idx]

def make_loader(
        events, 
        min = None,
        max = None,
        batch_size = 128,
        seq_len = 20,
        stride = 1,
        num_workers = 0,
        generator = None, 
        worker_init_fn = None,
        shuffle = True
        ):
    """
    Create dataloader for spatiotemporal point process data.
    :param events: a list of sequences of np shape [N, 3] or [N,4] if magnitude was been added, time is the first dimension
    :param batch_size: batch size
    :param seq_len: lookback window size
    :param stride: sliding window stride
    :param shuffle: whether to shuffle the data
    :param num_workers: number of workers for data loading
    :return: dataloader
    """
    dataset = SlidingWindowWrapper(events, min = min, max = max, lookback = seq_len, lookahead = stride, roll = True, device = 'cpu')
    return DataLoader(dataset, batch_size = batch_size, shuffle = shuffle, 
                      num_workers = num_workers, generator = generator, 
                      worker_init_fn = worker_init_fn, persistent_workers = False, pin_memory = True)
