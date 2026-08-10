import torch
import numpy as np
import random
import _pickle as pk
import config as default_config
from torch.utils.data import Dataset, DataLoader
import math

class SIMSDataset(Dataset):
    def __init__(self, mode, seed, config=default_config):
        raw_data_path = config.SIMS.raw_data_path
        self.mode = mode
        self.missing_rate_eval_test = config.missing_rate_eval_test
        self.missing_seed = seed

        with open(raw_data_path, 'rb') as f:
            data = pk.load(f)
        self.data = data

        self.text = data[self.mode]['text_bert'].astype(np.float32)
        self.vision = data[self.mode]['vision'].astype(np.float32)
        self.audio = data[self.mode]['audio'].astype(np.float32)

        self.raw_text = data[self.mode]['raw_text']
        self.size = len(self.raw_text)
        self.ids = data[self.mode]['id']
        self.labels = {
            'M': data[self.mode]['regression_labels'].astype(np.float32),
            'missing_rate_l': np.zeros_like(data[self.mode]['regression_labels']).astype(np.float32),
            'missing_rate_a': np.zeros_like(data[self.mode]['regression_labels']).astype(np.float32),
            'missing_rate_v': np.zeros_like(data[self.mode]['regression_labels']).astype(np.float32),
        }
        for m in "TAV":
                self.labels[m] = data[self.mode]['regression_labels_'+m]

        self.audio_lengths = data[self.mode]['audio_lengths']
        self.vision_lengths = data[self.mode]['vision_lengths']
        self.audio[self.audio == -np.inf] = 0

        if self.mode == 'train':
            missing_rate = [np.random.uniform(size=(len(data[self.mode]['regression_labels']), 1)) for i in range(3)]
            
            for i in range(3):
                sample_idx = random.sample([i for i in range(len(missing_rate[i]))], int(len(missing_rate[i])/2))
                missing_rate[i][sample_idx] = 0

            self.labels['missing_rate_l'] = missing_rate[0]
            self.labels['missing_rate_a'] = missing_rate[1]
            self.labels['missing_rate_v'] = missing_rate[2]
        
        else:
            missing_rate = [self.missing_rate_eval_test * np.ones((len(data[self.mode]['regression_labels']), 1)) for i in range(3)]
            self.labels['missing_rate_l'] = missing_rate[0]
            self.labels['missing_rate_a'] = missing_rate[1]
            self.labels['missing_rate_v'] = missing_rate[2]   

        self.text_m, self.text_length, self.text_mask, self.text_missing_mask = self.generate_m(self.text[:,0,:], self.text[:,1,:], None,
                                                                                missing_rate[0], self.missing_seed, mode='text')
        Input_ids_m = np.expand_dims(self.text_m, 1)
        Input_mask = np.expand_dims(self.text_mask, 1)
        Segment_ids = np.expand_dims(self.text[:,2,:], 1)
        self.text_m = np.concatenate((Input_ids_m, Input_mask, Segment_ids), axis=1) 

        self.audio_m, self.audio_length, self.audio_mask, self.audio_missing_mask = self.generate_m(self.audio, None, self.audio_lengths,
                                                                                    missing_rate[1], self.missing_seed, mode='audio')
        self.vision_m, self.vision_length, self.vision_mask, self.vision_missing_mask = self.generate_m(self.vision, None, self.vision_lengths,
                                                                                    missing_rate[2], self.missing_seed, mode='vision')
        self.__gen_mask()
        
    def __gen_mask(self):
        vision_tmp = torch.sum(torch.tensor(self.vision), dim=-1)
        vision_mask = (vision_tmp == 0)

        for i in range(self.size):
            vision_mask[i][0] = False
        vision_mask = torch.cat((vision_mask[:, 0:1], vision_mask), dim=-1)

        self.vision_padding_mask = vision_mask
        audio_tmp = torch.sum(torch.tensor(self.audio), dim=-1)
        audio_mask = (audio_tmp == 0)
        for i in range(self.size):
            audio_mask[i][0] = False
        audio_mask = torch.cat((audio_mask[:, 0:1], audio_mask), dim=-1)
        self.audio_padding_mask = audio_mask
    
    def generate_m(self, modality, input_mask, input_len, missing_rate, missing_seed, mode='text'):
        
        if mode == 'text':
            input_len = np.argmin(input_mask, axis=1)
        elif mode == 'audio' or mode == 'vision':
            input_mask = np.array([np.array([1] * length + [0] * (modality.shape[1] - length)) for length in input_len])
        np.random.seed(missing_seed)
        missing_mask = (np.random.uniform(size=input_mask.shape) > missing_rate.repeat(input_mask.shape[1], 1)) * input_mask
        
        assert missing_mask.shape == input_mask.shape
        
        if mode == 'text':
            # CLS SEG Token unchanged.
            for i, instance in enumerate(missing_mask):
                instance[0] = instance[input_len[i] - 1] = 1
            
            modality_m = missing_mask * modality + (100 * np.ones_like(modality)) * (input_mask - missing_mask) # UNK token: 100.
        elif mode == 'audio' or mode == 'vision':
            modality_m = missing_mask.reshape(modality.shape[0], modality.shape[1], 1) * modality
        
        return modality_m, input_len, input_mask, missing_mask

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        if (self.mode == 'train') and (index == 0):
            # missing_rate = [np.random.uniform(0, 0.5, size=(len(self.data[self.mode][self.train_mode+'_labels']), 1)) for i in range(3)]
            missing_rate = [np.random.uniform(size=(len(self.data[self.mode]['regression_labels']), 1)) for i in range(3)]
            
            for i in range(3):
                sample_idx = random.sample([i for i in range(len(missing_rate[i]))], int(len(missing_rate[i])/2))
                missing_rate[i][sample_idx] = 0

            self.labels['missing_rate_l'] = missing_rate[0]
            self.labels['missing_rate_a'] = missing_rate[1]
            self.labels['missing_rate_v'] = missing_rate[2]

            self.text_m, self.text_length, self.text_mask, self.text_missing_mask = self.generate_m(self.text[:,0,:], self.text[:,1,:], None,
                                                                                    missing_rate[0], self.missing_seed, mode='text')
            Input_ids_m = np.expand_dims(self.text_m, 1)
            Input_mask = np.expand_dims(self.text_mask, 1)
            Segment_ids = np.expand_dims(self.text[:,2,:], 1)
            self.text_m = np.concatenate((Input_ids_m, Input_mask, Segment_ids), axis=1) 

            self.audio_m, self.audio_length, self.audio_mask, self.audio_missing_mask = self.generate_m(self.audio, None, self.audio_lengths,
                                                                                        missing_rate[1], self.missing_seed, mode='audio')
            self.vision_m, self.vision_length, self.vision_mask, self.vision_missing_mask = self.generate_m(self.vision, None, self.vision_lengths,
                                                                                    missing_rate[2], self.missing_seed, mode='vision')


        sample = {
            'raw_text': self.raw_text[index],
            'text': torch.Tensor(self.text[index]),
            'text_m': torch.Tensor(self.text_m[index]), 
            'audio': torch.Tensor(self.audio[index]),
            'audio_m': torch.Tensor(self.audio_m[index]),
            'audio_padding_mask': torch.Tensor(self.audio_padding_mask[index]),
            'vision': torch.Tensor(self.vision[index]),
            'vision_m': torch.Tensor(self.vision_m[index]),
            'vision_padding_mask': torch.Tensor(self.vision_padding_mask[index]),
            'index': index,
            'id': self.ids[index],
            'labels': {k: torch.Tensor(v[index].reshape(-1)) for k, v in self.labels.items()}
        }

        return sample


def SIMSDataloader(type, batch_size=None, seed=None, shuffle=True, config=default_config):
    if batch_size is None:
        print('batch size not defined')
        return
    dataset = SIMSDataset(type, seed)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, pin_memory=True)

    return dataloader
