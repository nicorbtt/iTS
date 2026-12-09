import os
import numpy as np
import pandas as pd
from datetime import datetime
from functools import lru_cache, partial
from typing import Optional, Iterable
import torch
from datasets import Dataset, DatasetDict
from gluonts.dataset.field_names import FieldName
from gluonts.itertools import Cached, Cyclic
from gluonts.dataset.loader import as_stacked_batches
from gluonts.transform.sampler import InstanceSampler
from gluonts.transform import (
    AddAgeFeature,
    AddObservedValuesIndicator,
    AddTimeFeatures,
    AsNumpyArray,
    Chain,
    ExpectedNumInstanceSampler,
    InstanceSplitter,
    RemoveFields,
    # SelectFields,
    # SetField,
    TestSplitSampler,
    Transformation,
    ValidationSplitSampler,
    VstackFeatures,
    RenameFields,
)
from gluonts.time_feature import (
    time_features_from_frequency_str,
    # TimeFeature,
    # get_lags_for_frequency,
)

from transformers import PretrainedConfig

import lightgbm as lgb



### Datasets Metadata
# (context_length = w * h)
DATASETS_METADATA = {
    'Auto'          : {'N': 3000,   'len': 24,    'h': 6,     'freq' : 'M', 'start' : '2010-01-01', 'w' : 2},
    'RAF'           : {'N': 5000,   'len': 84,    'h': 12,    'freq' : 'M', 'start' : '1996-01-01', 'w' : 3},
    'carparts'      : {'N': 2509,   'len': 51,    'h': 6,     'freq' : 'M', 'start' : '1998-01-01', 'w' : 2},
    'UCI'           : {'N': 1191,   'len': 90,    'h': 14,    'freq' : 'D', 'start' : '2011-09-11', 'w' : 2},
    'M5'            : {'N': 30490,  'len': 1969,  'h': 28,    'freq' : 'D', 'start' : '2011-01-29', 'w' : 4},
    # M5 aggregated to item x state (L11) and item (L10), see data/m5_levels.py
    'M5_L11'        : {'N': 9147,   'len': 1969,  'h': 28,    'freq' : 'D', 'start' : '2011-01-29', 'w' : 4},
    'M5_L10'        : {'N': 3049,   'len': 1969,  'h': 28,    'freq' : 'D', 'start' : '2011-01-29', 'w' : 4}
}

### Import raw data from disk
def load_raw(dataset_name, datasets_folder_path):
    data_raw = pd.read_csv(os.path.join(datasets_folder_path, dataset_name, "data.csv"))
    data_info = {
        'h' : DATASETS_METADATA[dataset_name]['h'],
        'freq' : DATASETS_METADATA[dataset_name]['freq'],
        'start' : DATASETS_METADATA[dataset_name]['start'],
        'w' : DATASETS_METADATA[dataset_name]['w'],
        'len' : DATASETS_METADATA[dataset_name]['len']
    }
    return(data_raw, data_info)

### Create {training, validation, testing} datasets in the gluonts format
def subset_rows(n_series, size, draw):
    """Rows of a random subset of `size` series out of `n_series`, as sorted indices.

    Subsets of the same `draw` are nested: they are the first `size` entries of one fixed
    permutation, so the subset of 100 is inside the one of 1000, and so on.
    """
    perm = np.random.default_rng(1000 + draw).permutation(n_series)
    return np.sort(perm[:size])


def create_datasets(data, data_info, na_rm = True, zero_rm=True, zero_id = False, ids = None):
    """`ids`, if given, is the series id (feat_static_cat) of each row of `data`, in place of
    the running count -- e.g. to forecast series a model was not trained on."""
    @lru_cache(10_000)
    def convert_to_pandas_period(date, freq):
        return pd.Period(date, freq)
    def transform_start_field(batch, freq):
        batch["start"] = [convert_to_pandas_period(date, freq) for date in batch["start"]]
        return batch
    # Init data scructures 
    ds_train = {'start':None, 'target':[], 'feat_static_cat':[], 'feat_dynamic_real':[], 'item_id':[]}
    ds_valid = {'start':None, 'target':[], 'feat_static_cat':[], 'feat_dynamic_real':[], 'item_id':[]}
    ds_test  = {'start':None, 'target':[], 'feat_static_cat':[], 'feat_dynamic_real':[], 'item_id':[]}
    h = data_info['h']
    start_dt = datetime.strptime(data_info['start'], '%Y-%m-%d')
    ts_names = [f"S{i}" for i in range(1, data.shape[0]+1)]
    tsIdInc = 0
    # For each ts in the raw data append target, feat_static_cat (i.e., time series id) and start
    for i in range(data.shape[0]):
        if na_rm and np.sum(np.isnan(data.values[i,:])) > 0:
            continue
        if zero_rm and np.all(data.values[i,:-h*2]==0):
            continue
        if ids is not None:
            tsIdInc = int(ids[i])
        ds_train['target'].append(data.values[i,:-h*2])
        ds_train['feat_static_cat'].append([tsIdInc]); ds_train['item_id'].append(ts_names[i]); ds_train['feat_dynamic_real'].append(None)
        ds_valid['target'].append(data.values[i,:-h])
        ds_valid['feat_static_cat'].append([tsIdInc]); ds_valid['item_id'].append(ts_names[i]); ds_valid['feat_dynamic_real'].append(None)
        ds_test['target'].append(data.values[i,:])
        ds_test['feat_static_cat'].append([tsIdInc]); ds_test['item_id'].append(ts_names[i]); ds_test['feat_dynamic_real'].append(None)
        if not zero_id:
            tsIdInc = tsIdInc + 1
    ds_train['start'] = [start_dt]*len(ds_train['target'])
    ds_valid['start'] = [start_dt]*len(ds_valid['target'])
    ds_test['start']  = [start_dt]*len(ds_test['target'])
    # Build Dataset objects
    dataset = DatasetDict({
        'train': Dataset.from_dict(ds_train),
        'valid': Dataset.from_dict(ds_valid),
        'test': Dataset.from_dict(ds_test)
    })
    # Transform data (string) to datetime.datetime
    dataset['train'].set_transform(partial(transform_start_field, freq=data_info['freq']))
    dataset['valid'].set_transform(partial(transform_start_field, freq=data_info['freq']))
    dataset['test'].set_transform(partial(transform_start_field, freq=data_info['freq']))

    data_info['N'] = len(dataset['train']) if not zero_id else 1
    return(dataset)

### Transformations Chain
def create_transformation(freq: str, config: PretrainedConfig) -> Transformation:
    remove_field_names = []
    if config.get('num_static_real_features', 0) == 0:
        remove_field_names.append(FieldName.FEAT_STATIC_REAL)
    if config.get('num_dynamic_real_features', 0) == 0:
        remove_field_names.append(FieldName.FEAT_DYNAMIC_REAL)
    if config.get('num_static_categorical_features', 0) == 0:
        remove_field_names.append(FieldName.FEAT_STATIC_CAT)

    if freq =="M":
        freq="ME"

    return Chain(
        # step 1: remove static/dynamic fields if not specified
        [RemoveFields(field_names=remove_field_names)]
        # step 2: convert the data to NumPy (potentially not needed)
        + (
            [
                AsNumpyArray(
                    field=FieldName.FEAT_STATIC_CAT,
                    expected_ndim=1,
                    dtype=int
                )
            ]
            if config.get('num_static_categorical_features', 0) > 0
            else []
        )
        + (
            [
                AsNumpyArray(
                    field=FieldName.FEAT_STATIC_REAL,
                    expected_ndim=1,
                )
            ]
            if config.get('num_static_real_features', 0) > 0
            else []
        )
        + [
            AsNumpyArray(
                field=FieldName.TARGET,
                # n.b. we expect an extra dim for the multivariate case!
                expected_ndim=1,
            ),
            # step 3: handle the NaN's by filling in the target with zero
            # and return the mask (which is in the observed values)
            # true for observed values, false for nan's
            # the decoder uses this mask (no loss is incurred for unobserved values)
            # see loss_weights inside the xxxForPrediction model
            AddObservedValuesIndicator(
                target_field=FieldName.TARGET,
                output_field=FieldName.OBSERVED_VALUES,
            ),
            # step 4: add temporal features based on freq of the dataset
            # month of year in the case when freq="M"
            # these serve as positional encodings
            AddTimeFeatures(
                start_field=FieldName.START,
                target_field=FieldName.TARGET,
                output_field=FieldName.FEAT_TIME,
                time_features=time_features_from_frequency_str(freq),
                pred_length=config["prediction_length"],
            ),
            # step 5: add another temporal feature (just a single number)
            # tells the model where in its life the value of the time series is,
            # sort of a running counter
            AddAgeFeature(
                target_field=FieldName.TARGET,
                output_field=FieldName.FEAT_AGE,
                pred_length=config["prediction_length"],
                log_scale=True,
            ),
            # step 6: vertically stack all the temporal features into the key FEAT_TIME
            VstackFeatures(
                output_field=FieldName.FEAT_TIME,
                input_fields=[FieldName.FEAT_TIME, FieldName.FEAT_AGE]
                + (
                    [FieldName.FEAT_DYNAMIC_REAL]
                    if config.get('num_dynamic_real_features', 0) > 0
                    else []
                ),
            ),
            # step 7: rename to match HuggingFace names
            RenameFields(
                mapping={
                    FieldName.FEAT_STATIC_CAT: "static_categorical_features",
                    FieldName.FEAT_STATIC_REAL: "static_real_features",
                    FieldName.FEAT_TIME: "time_features",
                    FieldName.TARGET: "values",
                    FieldName.OBSERVED_VALUES: "observed_mask",
                }
            ),
        ]
    )

### Instance Splitters
def create_instance_splitter(
    config: PretrainedConfig,
    mode: str,
    train_sampler: Optional[InstanceSampler] = None,
    validation_sampler: Optional[InstanceSampler] = None,
) -> Transformation:
    assert mode in ["train", "validation", "test"]

    instance_sampler = {
        "train": train_sampler
        or ExpectedNumInstanceSampler(num_instances=1.0, min_future=config["prediction_length"]),
        "validation": validation_sampler
        or ValidationSplitSampler(min_future=config["prediction_length"]),
        "test": TestSplitSampler(),
    }[mode]

    return InstanceSplitter(
        target_field="values",
        is_pad_field=FieldName.IS_PAD,
        start_field=FieldName.START,
        forecast_start_field=FieldName.FORECAST_START,
        instance_sampler=instance_sampler,
        past_length=config['context_length'] + (max(config['lags_sequence']) if 'lags_sequence' in config.keys() else 0),
        future_length=config["prediction_length"],
        time_series_fields=["time_features", "observed_mask"],
    )

### DataLoaders
def create_train_dataloader(
    config: PretrainedConfig,
    freq,
    data,
    batch_size: int,
    num_batches_per_epoch: int,
    shuffle_buffer_length: Optional[int] = None,
    cache_data: bool = True,
    **kwargs,
) -> Iterable:
    PREDICTION_INPUT_NAMES = [
        "past_time_features",
        "past_values",
        "past_observed_mask",
        "future_time_features",
    ]
    if config.get('num_static_categorical_features', 0) > 0:
        PREDICTION_INPUT_NAMES.append("static_categorical_features")

    if config.get('num_static_real_features', 0) > 0:
        PREDICTION_INPUT_NAMES.append("static_real_features")

    TRAINING_INPUT_NAMES = PREDICTION_INPUT_NAMES + [
        "future_values",
        "future_observed_mask",
    ]

    transformation = create_transformation(freq, config)
    transformed_data = transformation.apply(data, is_train=True)
    if cache_data:
        transformed_data = Cached(transformed_data)

    # we initialize a Training instance
    instance_splitter = create_instance_splitter(config, "train")

    # the instance splitter will sample a window of
    # context length + lags + prediction length (from the 366 possible transformed time series)
    # randomly from within the target time series and return an iterator.
    stream = Cyclic(transformed_data).stream()
    training_instances = instance_splitter.apply(stream)
    
    return as_stacked_batches(
        training_instances,
        batch_size=batch_size,
        shuffle_buffer_length=shuffle_buffer_length,
        field_names=TRAINING_INPUT_NAMES,
        output_type=torch.tensor,
        num_batches_per_epoch=num_batches_per_epoch,
    )
def create_backtest_dataloader(
    config: PretrainedConfig,
    freq,
    data,
    batch_size: int,
    **kwargs,
):
    PREDICTION_INPUT_NAMES = [
        "past_time_features",
        "past_values",
        "past_observed_mask",
        "future_time_features",
    ] + ["future_values", "future_observed_mask"]
    if config.get('num_static_categorical_features', 0) > 0:
        PREDICTION_INPUT_NAMES.append("static_categorical_features")

    if config.get('num_static_real_features', 0) > 0:
        PREDICTION_INPUT_NAMES.append("static_real_features")

    transformation = create_transformation(freq, config)
    transformed_data = transformation.apply(data)

    # we create a Validation Instance splitter which will sample the very last
    # context window seen during training only for the encoder.
    instance_sampler = create_instance_splitter(config, "validation")

    # we apply the transformations in train mode
    testing_instances = instance_sampler.apply(transformed_data, is_train=True)
    
    return as_stacked_batches(
        testing_instances,
        batch_size=batch_size,
        output_type=torch.tensor,
        field_names=PREDICTION_INPUT_NAMES,
    )
def create_test_dataloader(
    config: PretrainedConfig,
    freq,
    data,
    batch_size: int,
    **kwargs,
):
    PREDICTION_INPUT_NAMES = [
        "past_time_features",
        "past_values",
        "past_observed_mask",
        "future_time_features",
    ]
    if config.get('num_static_categorical_features', 0) > 0:
        PREDICTION_INPUT_NAMES.append("static_categorical_features")

    if config.get('num_static_real_features', 0) > 0:
        PREDICTION_INPUT_NAMES.append("static_real_features")

    transformation = create_transformation(freq, config)
    transformed_data = transformation.apply(data, is_train=False)

    # We create a test Instance splitter to sample the very last
    # context window from the dataset provided.
    instance_sampler = create_instance_splitter(config, "test")

    # We apply the transformations in test mode
    testing_instances = instance_sampler.apply(transformed_data, is_train=False)
    
    return as_stacked_batches(
        testing_instances,
        batch_size=batch_size,
        output_type=torch.tensor,
        field_names=PREDICTION_INPUT_NAMES,
    )
def create_dataloaders(config, datasets, data_info, batch_size=128, num_batches_per_epoch=100):

    # hack ;)
    if not isinstance(config, PretrainedConfig):
        config = {
            {
                'num_feat_static_cat' : 'num_static_categorical_features',
                'num_feat_static_real' : 'num_static_real_features',
                'num_feat_dynamic_real' : 'num_dynamic_real_features',
                'lags_seq' : 'lags_sequence'
            }.get(k, k): v for k, v in config.items()}
    else:
        config = config.__dict__
    
    train_dataloader = create_train_dataloader(config=config, 
                                               freq=data_info['freq'], 
                                               data=datasets['train'], 
                                               batch_size=batch_size, 
                                               num_batches_per_epoch=num_batches_per_epoch)   
    valid_dataloader = create_backtest_dataloader(config=config, 
                                                  freq=data_info['freq'], 
                                                  data=datasets['valid'],
                                                  batch_size=batch_size)
    # The test forecasts cover the last h steps of datasets['test'], so they are made from
    # datasets['valid'] (the same series without those h steps), as local.py does: the
    # test split sampler cuts the context at the END of the series it is given. Built on
    # datasets['test'], the context ended with the test actuals themselves.
    test_dataloader = create_test_dataloader(config=config, 
                                             freq=data_info['freq'], 
                                             data=datasets['valid'], 
                                             batch_size=batch_size)
    return (train_dataloader, valid_dataloader, test_dataloader)
    


def create_tabular(config, datasets, data_info, train_tab_len = None):

    # hack ;)
    if not isinstance(config, PretrainedConfig):
        config = {
            {
                'num_feat_static_cat' : 'num_static_categorical_features',
                'num_feat_static_real' : 'num_static_real_features',
                'num_feat_dynamic_real' : 'num_dynamic_real_features',
                'lags_seq' : 'lags_sequence'
            }.get(k, k): v for k, v in config.items()}
    else:
        config = config.__dict__

    forecasts = "multitarget"
    train_tab_len = 20 * len(datasets['train']) if train_tab_len is None else train_tab_len
    
    train_dataloader = create_train_dataloader(config=config, 
                                               freq=data_info['freq'], 
                                               data=datasets['train'], 
                                               batch_size=train_tab_len, 
                                               num_batches_per_epoch=1)

    tab_indices = np.random.randint(0, data_info['h'], size=train_tab_len)
    batch = next(iter(train_dataloader))
    X = np.concatenate([
        batch['static_categorical_features'].numpy(),
        batch['past_values'][:, -config['context_length']:].numpy(),
        batch['past_time_features'][:, -config['context_length']:, -1].numpy()
    ], axis=1)

    if forecasts == "autoregressive":
        X = np.concatenate([X, batch['future_time_features'][:, 0, -1].numpy().reshape(train_tab_len, -1)], axis=1)
        y = batch['future_target'][:, -1].numpy()

    if forecasts == "multitarget":
        tab_indices = np.random.randint(0, data_info['h'], size=train_tab_len)
        X = np.concatenate([
            X, 
            np.array([batch['future_time_features'][i, j, -1].numpy().item() for i, j in enumerate(tab_indices)]).reshape(train_tab_len, -1), 
            tab_indices.reshape(train_tab_len, 1)
            ], axis=1, dtype=np.float32)
        y = np.array([batch['future_values'][i, j].numpy().item() for i, j in enumerate(tab_indices)]).astype(np.float32)

    train_tabular = (X, y)#lgb.Dataset(X, label=y, categorical_feature=[0])

    valid_dataloader = create_backtest_dataloader(config=config, 
                                                  freq=data_info['freq'], 
                                                  data=datasets['valid'],
                                                  batch_size=len(datasets['valid']))
    
    batch = next(iter(valid_dataloader))
    X = np.concatenate([
            batch['static_categorical_features'].numpy(),
            batch['past_values'][:, -config['context_length']:].numpy(),
            batch['past_time_features'][:, -config['context_length']:, -1].numpy(),
        ], axis=1)
    X_list, y_list = [], []

    if forecasts == "autoregressive":
        X_list.append(np.concatenate([X, batch['future_time_features'][:, 0, -1].numpy().reshape(-1, 1)], axis=1))
        y_list.append(batch['future_target'][:, 0].numpy().astype(np.float32))

    if forecasts == "multitarget":
        for i in range(data_info['h']):
            X_list.append(
                np.concatenate([
                    X, 
                    batch['future_time_features'][:, i, -1].numpy().reshape(-1, 1), 
                    np.full((len(datasets['valid']), 1), i)
                ], axis=1, dtype=np.float32))
            y_list.append(batch['future_values'][:, i].numpy().astype(np.float32)) 
        # X = np.concatenate([
        #     np.concatenate([X]*data_info['h'], axis=0),
        #     np.repeat(batch['future_time_features'][0, :, -1].numpy(), len(datasets['train'])).reshape(-1, 1),
        #     np.repeat(np.arange(data_info['h']), len(datasets['train'])).reshape(-1, 1),
        #     ], axis=1)    
        # y = np.concatenate([batch['future_values'][:, i].numpy() for i in range(data_info['h'])])

    valid_tabular = [(X, y) for X, y in zip(X_list, y_list)]

    # Context from datasets['valid'], not datasets['test']: see create_dataloaders.
    test_dataloader = create_test_dataloader(config=config, 
                                             freq=data_info['freq'], 
                                             data=datasets['valid'], 
                                             batch_size=len(datasets['valid']))
    batch = next(iter(test_dataloader))
    X = np.concatenate([
            batch['static_categorical_features'].numpy(),
            batch['past_values'][:, -config['context_length']:].numpy(),
            batch['past_time_features'][:, -config['context_length']:, -1].numpy(),
        ], axis=1)
    X_list = []

    if forecasts == "autoregressive":
        X_list.append(np.concatenate([X, batch['future_time_features'][:, 0, -1].numpy().reshape(-1, 1)], axis=1))

    if forecasts == "multitarget":
        for i in range(data_info['h']):
            X_list.append(
                np.concatenate([
                    X, 
                    batch['future_time_features'][:, i, -1].numpy().reshape(-1, 1), 
                    np.full((len(datasets['test']), 1), i)
                ], axis=1, dtype=np.float32))

        # X = np.concatenate([
        #     np.concatenate([X]*data_info['h'], axis=0),
        #     np.repeat(batch['future_time_features'][0, :, -1].numpy(), len(datasets['test'])).reshape(-1, 1),
        #     np.repeat(np.arange(data_info['h']), len(datasets['test'])).reshape(-1, 1),
        #     ], axis=1)
        
    test_tabular = [(X, None) for X in X_list]

    return (train_tabular, valid_tabular, test_tabular)