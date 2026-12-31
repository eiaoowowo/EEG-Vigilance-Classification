%% Microstate analysis script
% Raw/preprocessed EEG data are not included in this repository due to
% privacy and ethical restrictions on human participant recordings.
% To run this script, set the environment variable EEG_DATA_DIR to your
% local data folder, or place the preprocessed EEGLAB .set files in ./data.

dataDir = getenv('EEG_DATA_DIR');
if isempty(dataDir)
    dataDir = fullfile(pwd, 'data');
end
folderPath = dataDir;

files = dir(fullfile(folderPath, '*.set'));
EEGFiles = files;
m = numel(EEGFiles);

if m == 0
    error('No .set files found in %s', folderPath);
end

for i = 1:m
    EEG = pop_loadset('filename', EEGFiles(i).name, 'filepath', folderPath);
    % Optional band-pass filtering (disabled by default):
    % EEG = pop_eegfiltnew(EEG, 'locutoff', 8);   % high-pass 8 Hz
    % EEG = pop_eegfiltnew(EEG, 'hicutoff', 13);  % low-pass 13 Hz
    [ALLEEG, EEG, CURRENTSET] = eeg_store(ALLEEG, EEG, 0);
    eeglab redraw; % updates EEGLAB datasets
end

%% 3.3.2 Select data for microstate analysis
[EEG, ALLEEG] = pop_micro_selectdata(EEG, ALLEEG, ...
    'datatype', 'spontaneous', ...
    'avgref', 1, ...
    'normalise', 0, ...
    'MinPeakDist', 10, ...
    'Npeaks', 1000, ...
    'GFPthresh', 1, ...
    'dataset_idx', 1:m);

% Store data in a new EEG structure
[ALLEEG, EEG] = eeg_store(ALLEEG, EEG, CURRENTSET);
eeglab redraw; % updates EEGLAB datasets

%% 3.4 Microstate segmentation
% Select the "GFPpeak" dataset and make it the active set
[ALLEEG, EEG, CURRENTSET] = pop_newset(ALLEEG, EEG, m, ...
    'retrieve', m+1, 'study', 0);
eeglab redraw;

% Perform the microstate segmentation
EEG = pop_micro_segment(EEG, ...
    'algorithm', 'modkmeans', ...
    'sorting', 'Global explained variance', ...
    'Nmicrostates', 3:6, ...
    'verbose', 1, ...
    'normalise', 0, ...
    'Nrepetitions', 100, ...
    'max_iterations', 1000, ...
    'threshold', 1e-06, ...
    'fitmeas', 'CV', ...
    'optimised', 1);

[ALLEEG, EEG] = eeg_store(ALLEEG, EEG, CURRENTSET);

%% 3.5 Review and select microstate segmentation
%% 3.5.1 Plot microstate prototype topographies
figure;
MicroPlotTopo(EEG, 'plot_range', []);

%% 3.5.2 Select active number of microstates
EEG = pop_micro_selectNmicro(EEG);
[ALLEEG, EEG] = eeg_store(ALLEEG, EEG, CURRENTSET);

%% Import microstate prototypes from the GFPpeak dataset to datasets to back-fit
% Dataset m+1 is the GFPpeaks dataset containing the microstate prototypes
for i = 1:m
    fprintf('Importing prototypes and backfitting for dataset %i\n', i);

    [ALLEEG, EEG, CURRENTSET] = pop_newset(ALLEEG, EEG, CURRENTSET, ...
        'retrieve', i, 'study', 0);

    EEG = pop_micro_import_proto(EEG, ALLEEG, m+1);

    %% 3.6 Back-fit microstates on EEG
    EEG = pop_micro_fit(EEG, 'polarity', 0);

    %% 3.7 Temporally smooth microstate labels
    EEG = pop_micro_smooth(EEG, ...
        'label_type', 'backfit', ...
        'smooth_type', 'reject segments', ...
        'minTime', 30, ...
        'polarity', 0);

    %% 3.9 Calculate microstate statistics
    EEG = pop_micro_stats(EEG, ...
        'label_type', 'backfit', ...
        'polarity', 0);
    [ALLEEG, EEG] = eeg_store(ALLEEG, EEG, CURRENTSET);

    EEG = pop_micro_stats(EEG, ...
        'label_type', 'backfit', ...
        'polarity', 0);

    GEV(i) = EEG.microstate.stats.GEVtotal; % global explained variance per subject
    Occurence(i, :) = EEG.microstate.stats.Occurence; % occurrence rate
    Duration(i, :) = EEG.microstate.stats.Duration; % mean duration
    Coverage(i, :) = EEG.microstate.stats.Coverage; % time coverage
    eee = EEG.microstate.stats.TP';
    TP(i, :) = eee(:); % transition probabilities
    sequence(i, :) = EEG.microstate.fit.labels;
    % MspatCorr(i, :) = EEG.microstate.stats.MspatCorr; % spatial correlation
    [ALLEEG, EEG] = eeg_store(ALLEEG, EEG, CURRENTSET);
end

Common_index = [Duration, Coverage, Occurence, TP]; % summary results
all_sequence = [sequence];

%% 3.8 Illustrating microstate segmentation
% Plotting GFP of active microstates for the first 1500 ms for subject 1
[ALLEEG, EEG, CURRENTSET] = pop_newset(ALLEEG, EEG, CURRENTSET, ...
    'retrieve', 1, 'study', 0);
figure;
MicroPlotSegments(EEG, ...
    'label_type', 'backfit', ...
    'plotsegnos', 'first', ...
    'plot_time', [2200 16000], ...
    'plottopos', 1);
eeglab redraw;