import subprocess
import argparse
import os
import sys
import numpy as np
from datetime import datetime
import json

from dataloader import load_raw, create_datasets
from visual import Logger, run_provenance
from models import LocalModel
from measures import compute_intermittent_indicators, quantile_loss_scaled_mae, quantile_loss, quantile_loss_scaled_in_sample, rmsse, m5_competition_metrics, dataset_qlevels, is_m5, QLEVELS

# GAS-NB divergence rule: a series fails if its mean forecast exceeds
# max(GASNB_FACTOR x the largest value of its history, GASNB_FLOOR)
GASNB_FACTOR, GASNB_FLOOR = 10.0, 10.0

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="iLocGlob: global vs local models for intermittent time series forecasting")
    parser.add_argument('--dataset_name', type=str, choices=['OnlineRetail', 'Auto', 'RAF', 'carparts', 'syph', 'M5', 'M5_L11', 'M5_L10', 'crime', 'VN1', 'UCI'], required=True, help='Specify dataset name')
    parser.add_argument('--model', type=str, choices=['ISQ', 'iETS', 'tweedieGP', 'MW', 'gasNB'], required=True, help="Specify model")
    parser.add_argument('--silent', '-s', action='store_true', help='Silent, i.e. no verbose')
    parser.add_argument('--log', '-log', action='store_true', help='Whether to save the log')
    parser.add_argument('--out_root', type=str, default=None, help='Root folder for the run, default is trained_models/. Set it to keep a study out of the main tree')
    parser.add_argument('--keep_failed', action='store_true', help='(gasNB) keep the forecasts of the series where the recursion diverges, instead of the all-zero forecast used in the paper')
    parser_args = parser.parse_args()


    dt = datetime.now().strftime("%Y-%m-%d-%H-%M-%S-%f")
    model_folder_name = (
        parser_args.model + "__" +
        parser_args.dataset_name + "__" +
        dt
    )
    trained_models_dir = (
        parser_args.out_root if parser_args.out_root
        else ("/opt/trained_models" if os.environ.get("IS_DOCKER") == "1"
              else os.path.join(os.getcwd(), "trained_models")))
    model_folder_path = os.path.join(trained_models_dir, model_folder_name)
    if not os.path.exists(model_folder_path):
        os.makedirs(model_folder_path)
        os.makedirs(os.path.join(model_folder_path, "forecasts"))
    
    stdout = open(os.path.join(model_folder_path, "log.txt"), 'x') if parser_args.log else sys.stdout
    logger = Logger(disable=parser_args.silent, stdout=stdout)
    # Import data
    logger.log(f"Loading dataset {parser_args.dataset_name}")
    data_raw, data_info = load_raw(dataset_name=parser_args.dataset_name, datasets_folder_path=os.path.join("data"))

    # Compute intermittent indicators
    logger.log(f"Computing intermittent indicators")
    adi, cv2 = compute_intermittent_indicators(data_raw, data_info['h'])

    # create datasets and buil the model
    datasets = create_datasets(data_raw, data_info)
    qlevels = dataset_qlevels(parser_args.dataset_name)
    model = LocalModel(parser_args.model, data_info, qlevels=qlevels)

    logger.log("Generate forecasts")
    mean_forecasts_list, quantile_forecasts_list = [], []
    for i, y in enumerate(datasets['valid'][:]['target']):
        logger.log("Series " + str(i+1) + " out of " + str(len(datasets['valid'])))
        mean_forecast, quantiles_forecast = model.forecast(y)
        mean_forecasts_list.append(mean_forecast)
        quantile_forecasts_list.append(quantiles_forecast)
    mean_forecasts = np.array(mean_forecasts_list)
    quantile_forecasts = np.array(quantile_forecasts_list)

    actuals = np.array([x["target"][-data_info['h']:] for x in datasets['test']])
    insample = np.array([x["target"][:-data_info['h']] for x in datasets['test']])
    assert quantile_forecasts.shape == (*actuals.shape, len(qlevels))
    assert mean_forecasts.shape == actuals.shape

    # GAS-NB: on a few series its latent level diverges along the horizon and the sampled
    # paths grow by orders of magnitude (on M5, a mean forecast of 4e5 for a series that
    # never sold more than 5). Such a series gets the all-zero forecast, the most penalising
    # of the treatments compared in rebuttal/gasnb_failures.py. The rule looks only at the
    # forecast and the history, never at the test data.
    failed = None
    if parser_args.model == 'gasNB' and not parser_args.keep_failed:
        failed = mean_forecasts.max(axis=1) > np.maximum(GASNB_FACTOR * insample.max(axis=1), GASNB_FLOOR)
        mean_forecasts[failed] = 0.
        quantile_forecasts[failed] = 0.
        logger.log(f"GAS-NB: {failed.sum()} of {len(failed)} series diverged, set to the zero forecast")
    np.save(os.path.join(model_folder_path, os.path.join("forecasts", "mean_forecasts.npy")), mean_forecasts)
    for k, q in enumerate(qlevels):
        np.save(os.path.join(model_folder_path, os.path.join("forecasts", "q"+str(q)+".npy")), quantile_forecasts[:,:,k])
    np.save(os.path.join(model_folder_path, os.path.join("forecasts", "actuals.npy")), actuals)

    # The measures below are defined on QLEVELS and index the last axis positionally,
    # so set the full array aside: on M5 it also carries the M5 uncertainty levels.
    quantile_forecasts_all, quantile_forecasts = quantile_forecasts, quantile_forecasts[:, :, :len(QLEVELS)]
    json.dump({'datetime': dt, 
                'dataset': parser_args.dataset_name, 
                'model': parser_args.model,
                **({'failed_series_zeroed': {
                    'rule': f"mean forecast > max({GASNB_FACTOR:g} x max of the training history, {GASNB_FLOOR:g})",
                    'n_failed': int(failed.sum()), 'n_series': int(len(failed)),
                    'rows': np.flatnonzero(failed).tolist()}} if failed is not None else {}),
                **run_provenance()}, open(os.path.join(model_folder_path, "experiment.json"), "w"), indent=4)


    logger.log("Computing performance measures")
    idx_intermittent = np.logical_and(adi >= 1.32, cv2 < .49)
    idx_intermittent_and_lumpy = adi >= 1.32
    non_smooth = adi > 1.
    metrics = {
        'quantile_loss' : {
            'all' : quantile_loss(actuals, quantile_forecasts),
            'intermittent' : quantile_loss(actuals[idx_intermittent,:], quantile_forecasts[idx_intermittent,:,:]),
            'intermittent_and_lumpy' : quantile_loss(actuals[idx_intermittent_and_lumpy,:], quantile_forecasts[idx_intermittent_and_lumpy,:,:]),
            'non-smooth' : quantile_loss(actuals[non_smooth,:], quantile_forecasts[non_smooth,:,:])         
            },
        'quantile_loss_scaled_in_sample' : {
            'all' : quantile_loss_scaled_in_sample(actuals, quantile_forecasts, insample),
            'intermittent' : quantile_loss_scaled_in_sample(actuals[idx_intermittent,:], quantile_forecasts[idx_intermittent,:,:], insample[idx_intermittent,:]),
            'intermittent_and_lumpy' : quantile_loss_scaled_in_sample(actuals[idx_intermittent_and_lumpy,:], quantile_forecasts[idx_intermittent_and_lumpy,:,:], insample[idx_intermittent_and_lumpy,:]),
            'non-smooth' : quantile_loss_scaled_in_sample(actuals[non_smooth,:], quantile_forecasts[non_smooth,:,:], insample[non_smooth,:])         
            },          
        'quantile_loss_scaled_mae' : {
            'all' : quantile_loss_scaled_mae(actuals, quantile_forecasts, insample),
            'intermittent' : quantile_loss_scaled_mae(actuals[idx_intermittent,:], quantile_forecasts[idx_intermittent,:,:], insample[idx_intermittent,:]), 
            'intermittent_and_lumpy' : quantile_loss_scaled_mae(actuals[idx_intermittent_and_lumpy,:], quantile_forecasts[idx_intermittent_and_lumpy,:,:], insample[idx_intermittent_and_lumpy,:]),
            'non-smooth' : quantile_loss_scaled_mae(actuals[non_smooth,:], quantile_forecasts[non_smooth,:,:], insample[non_smooth,:])         
            },
        'rmsse': {
            'all' : rmsse(actuals, mean_forecasts, insample),
            'intermittent' : rmsse(actuals[idx_intermittent,:], mean_forecasts[idx_intermittent,:], insample[idx_intermittent,:]),
            'intermittent_and_lumpy' : rmsse(actuals[idx_intermittent_and_lumpy,:], mean_forecasts[idx_intermittent_and_lumpy,:], insample[idx_intermittent_and_lumpy,:]),
            'non-smooth' : rmsse(actuals[non_smooth,:], mean_forecasts[non_smooth,:], insample[non_smooth,:])         
            }
    }
    if is_m5(parser_args.dataset_name):
        logger.log("Computing the M5 competition measures (wRMSSE, wSPL)")
        metrics.update(m5_competition_metrics(
            mean_forecasts, quantile_forecasts_all,
            subsets={
                'all': np.ones(len(actuals), dtype=bool),
                'intermittent': idx_intermittent,
                'intermittent_and_lumpy': idx_intermittent_and_lumpy,
                'non-smooth': non_smooth,
            },
            qlevels=qlevels,
            data_folder=os.path.join("data", parser_args.dataset_name),
            h=data_info['h'],
            data=data_raw.values))

    json.dump(metrics, open(os.path.join(model_folder_path,"metrics.json"), "w"), indent=4)
    logger.log(f"End. Find results in {model_folder_path}")
    logger.off()

    
        

        




