"""The file paths of the pipeline's inputs and outputs."""


class FileNames(object):
    """Convenience class for managing file paths"""
    def __init__(self, analysis_root):
        """Initialize the FileNames object with the analysis root directory.

        Parameters
        ----------
        analysis_root : Path
            The root directory for the analysis outputs.
        """
        self.analysis_root = analysis_root
        # The ML results and the outputs that combine DL and ML (results_*,
        # stats_fig3_4_*) of the min-max scaled ML input have the suffix
        # '_mlminmax' (the archived raw-input results have none)
        self.ml_tag = "_mlminmax"

    @property
    def data_dir(self):
        data_dir = self.analysis_root / 'data'
        data_dir.mkdir(parents=True, exist_ok=True)
        return data_dir

    @property
    def dl_dir(self):
        dl_dir = self.analysis_root / 'dl_models'
        dl_dir.mkdir(parents=True, exist_ok=True)
        return dl_dir

    @property
    def ml_dir(self):
        ml_dir = self.analysis_root / 'ml_models'
        ml_dir.mkdir(parents=True, exist_ok=True)
        return ml_dir

    @property
    def tfr_dir(self):
        tfr_dir = self.dl_dir / 'tfr'
        tfr_dir.mkdir(parents=True, exist_ok=True)
        return tfr_dir

    @property
    def included_subjects(self):
        return self.data_dir / "included_subjects.csv"

    @property
    def ages_all_subjects(self):
        return self.data_dir / "ages_all_subjects.npy"

    @property
    def tfr_subject_order(self):
        """Fixed random subject order used when writing the TFRecords."""
        return self.data_dir / "tfr_subject_order.npy"

    def fc_data(self, lower_triangle, upper_triangle, sensor_space=False):
        """Per-subject min-max scaled FC of all subjects (fc_02), shape
        (n_subjects, n_nodes, n_nodes, n_freqs)."""
        space_str = "sensor_space_" if sensor_space else "source_space_"
        return self.data_dir / (f"{space_str}fc_data_all_subjects_"
                                f"{lower_triangle}_{upper_triangle}"
                                f"_min_max_scaled.npy")

    @property
    def dummy_data_dir(self):
        dummy_dir = self.analysis_root / "dummy_fc_data"
        dummy_dir.mkdir(parents=True, exist_ok=True)
        return dummy_dir

    @property
    def dummy_fc_data(self):
        return self.dummy_data_dir / "dummy_fc.npy"

    @property
    def dummy_ages(self):
        return self.dummy_data_dir / "dummy_ages.npy"

    @property
    def hyperparam_dir(self):
        hyperparam_dir = self.dl_dir / 'hyperparameters'
        hyperparam_dir.mkdir(parents=True, exist_ok=True)
        return hyperparam_dir

    def dl_run_dir(self, model_name, data_id, run_idx):
        """Folder of one DL training run (model, outer-fold data id, run).

        dl_03 points mneflow's output path here, so the run's metadata
        (<data_id>_meta.pkl, with its weights and patterns), saved models
        and logs are kept apart from the other runs, also when several runs
        on the same dataset train at the same time.
        """
        run_dir = (self.dl_dir / 'runs'
                   / f"{model_name}_{data_id}_run{run_idx}")
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def dl_predictions(self, model_name, data_id, run_idx):
        """Outer-fold test predictions of one trained DL model (CSV).

        data_id is the outer-fold data id (utils.outer_data_id).
        """
        pred_dir = self.dl_dir / 'predictions'
        pred_dir.mkdir(parents=True, exist_ok=True)
        return pred_dir / f"{model_name}_{data_id}_run{run_idx}.csv"

    def dl_run_patterns(self, model_name, data_id, run_idx):
        """Spatial patterns and ROI labels of one trained DL model."""
        return self.dl_run_dir(model_name, data_id, run_idx) / "patterns.pkl"

    def dl_occlusion_results(self, model_name, data_id, run_idx):
        """Occlusion results of one trained DL model (CSV, dl_03
        --occlusion): the ensemble's outer-fold scores with each parcel set
        occluded."""
        out_dir = self.dl_dir / 'predictions' / 'occlusion'
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir / f"{model_name}_{data_id}_run{run_idx}.csv"

    def hyperparam_file(self, model_name):
        return self.hyperparam_dir / f"{model_name}_hyperparameters.json"

    def fc_flat(self, metric, fband, sensor_space=False):
        """Flattened per-subject min-max scaled FC (lower triangle) at all
        frequencies or averaged in a band (fc_03)."""
        space_str = "sensor_space_" if sensor_space else "source_space_"
        return self.data_dir / (f"{space_str}fc_data_all_subjects_{metric}"
                                f"_fband_{fband}_min_max_scaled_flat.npy")

    def graph_features(self, metric, sensor_space=False):
        space_str = "sensor_space_" if sensor_space else "source_space_"
        return self.ml_dir / (f"{space_str}graph_features_all_subjects_"
                              f"{metric}.nc")

    def con_features(self, metric, sensor_space=False):
        """FC features of the ML models (ml_01), from the per-subject
        min-max scaled FC."""
        space_str = "sensor_space_" if sensor_space else "source_space_"
        return self.ml_dir / (f"{space_str}con_features_all_subjects_"
                              f"{metric}_min_max_scaled.nc")

    def ml_results(self, model_name, metric, sensor_space=False,
                   use_graph_features=False):
        space_str = "sensor_space_" if sensor_space else "source_space_"
        graph_str = "graph_" if use_graph_features else ""
        return self.ml_dir / (f"{space_str}{metric}_{graph_str}{model_name}_"
                              f"results{self.ml_tag}.csv")

    @property
    def results_summary(self):
        return self.analysis_root / f"results_summary{self.ml_tag}.csv"

    @property
    def results_runs(self):
        return self.analysis_root / f"results_runs{self.ml_tag}.csv"

    @property
    def results_folds(self):
        return self.analysis_root / f"results_folds{self.ml_tag}.csv"

    @property
    def stats_tests(self):
        """Statistical tests of figures 3 and 4 (plot_fig3_4)."""
        return self.analysis_root / f"stats_fig3_4_tests{self.ml_tag}.csv"

    @property
    def stats_groups(self):
        """Means and SDs of the groups in figures 3 and 4 (plot_fig3_4)."""
        return self.analysis_root / f"stats_fig3_4_groups{self.ml_tag}.csv"

    def pattern_stats(self, name):
        """Outputs of dl_04_pattern_analysis: stability, stability_pairs, parcels, freqs,
        occlusion_folds, occlusion_tests."""
        return self.analysis_root / f"stats_pattern_{name}.csv"

    @property
    def figure_dir(self):
        figure_dir = self.analysis_root / "figures"
        figure_dir.mkdir(parents=True, exist_ok=True)
        return figure_dir

    @property
    def dummy_model_results(self):
        return self.analysis_root / "dummy_model_results.csv"


class SubFileNames(object):
    """Convenience class to manage subject-specific file paths for MEG
    connectivity analysis."""
    def __init__(self, source_data_dir, analysis_root, subject):
        """Initialize the SubFileNames object with directory paths and
        subject ID.

        Parameters
        ----------
        source_data_dir : Path
            The source directory where the MEG connectivity data is stored.
        analysis_root : Path
            The root directory for the analysis outputs.
        subject : str
            The subject ID for which to manage file paths.
        """
        self.source_data_dir = source_data_dir
        self.analysis_root = analysis_root
        self.subject = subject

    @property
    def connectivity_dir(self):
        return self.source_data_dir / self.subject / "connectivity"

    @property
    def fc_data_dir(self):
        fc_data_dir = self.analysis_root / "fc_data" / self.subject
        fc_data_dir.mkdir(parents=True, exist_ok=True)
        return fc_data_dir

    @property
    def source_aec(self):
        aec_file_path = (
            self.connectivity_dir /
            f'{self.subject}_task-rest_proc-tsss_meg_mean_flip_connectivity-'
            f'matrix_aec_cwt_morlet_n-cycles-5_broad_1_000'
            f'-100_000Hz_aparc_nimeg_averaged.npy')
        if aec_file_path.exists():
            return aec_file_path
        else:
            raise FileNotFoundError(f"AEC file not found for subject "
                                    f"{self.subject} at "f"{aec_file_path}")

    @property
    def source_wpli(self):
        wpli_file_path = (
            self.connectivity_dir /
            f'{self.subject}_task-rest_proc-tsss_meg_mean_flip_connectivity-'
            f'matrix_wpli_cwt_morlet_n-cycles-5_broad_1_000'
            f'-100_000Hz_aparc_nimeg_averaged.npy')
        if wpli_file_path.exists():
            return wpli_file_path
        else:
            raise FileNotFoundError(f"WPLI file not found for subject "
                                    f"{self.subject} at "f"{wpli_file_path}")

    @property
    def epochs(self):
        epoch_file = (self.source_data_dir / self.subject / "epochs" /
                      f'{self.subject}_task-rest_proc-tsss_meg-epo.fif')
        if epoch_file.exists():
            return epoch_file
        else:
            return None

    @property
    def sensor_wpli_dir(self):
        wpli_dir = self.fc_data_dir / "sensor_wpli"
        wpli_dir.mkdir(parents=False, exist_ok=True)
        return wpli_dir
    
    @property
    def sensor_wpli(self):
        return self.sensor_wpli_dir / (
            f'{self.subject}_task-rest_connectivity-matrix_wpli_morlet_'
            'n-cycles-5_broad_1_000-100_000Hz_sensor_space_204_gradiometers.npy')

    @property
    def sensor_aec_dir(self):
        aec_dir = self.fc_data_dir / "sensor_aec"
        aec_dir.mkdir(parents=False, exist_ok=True)
        return aec_dir
        
    @property
    def sensor_aec(self):
        return self.sensor_aec_dir / (
            f'{self.subject}_task-rest_connectivity-matrix_aec_morlet_'
            'n-cycles-5_broad_1_000-100_000Hz_sensor_space_204_gradiometers.npy')
