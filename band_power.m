% Compute band power for EEGLAB datasets (MATLAB version)
% Requires EEGLAB on the MATLAB path.
% Raw/preprocessed EEG data are not included in this repository due to
% privacy and ethical restrictions on human participant recordings.

clear; clc;

% ==================== User settings ====================
dataDir = getenv('EEG_DATA_DIR');
if isempty(dataDir)
    dataDir = fullfile(pwd, 'data');
end

outputDir = getenv('EEG_OUTPUT_DIR');
if isempty(outputDir)
    outputDir = pwd;
end
if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end

outputFile = fullfile(outputDir, 'band_power.csv');

freqBands = struct('delta', [0.5 4], 'theta', [4 8], ...
                   'alpha', [8 13], 'beta', [13 30]);
% =======================================================

% Start EEGLAB without GUI
if ~exist('eeglab', 'file')
    error('EEGLAB not found. Please install EEGLAB and add it to the MATLAB path.');
end
eeglab('nogui');

% Find all .set files, including subfolders
setFiles = dir(fullfile(dataDir, '**', '*.set'));
if isempty(setFiles)
    error('No .set files found in the specified data directory.');
end
fprintf('Found %d .set files\n', length(setFiles));

% Store results
results = table();

% Process each file
for i = 1:length(setFiles)
    setPath = fullfile(setFiles(i).folder, setFiles(i).name);

    % Use anonymized subject IDs in public outputs.
    % Keep any original ID mapping privately and do not upload it.
    subjID = sprintf('sub-%03d', i);

    fprintf('Processing file (%d/%d): %s\n', i, length(setFiles), subjID);

    try
        % Load data
        EEG = pop_loadset('filename', setFiles(i).name, ...
                          'filepath', setFiles(i).folder);

        if isempty(EEG.data)
            error('EEG data is empty.');
        end

        % Compute power spectral density using pwelch
        % 2-s Hanning window, 50% overlap, sampling rate EEG.srate
        window = round(2 * EEG.srate);
        noverlap = round(window * 0.5);
        nfft = 2^nextpow2(window);

        nChannels = EEG.nbchan;
        psd_all = [];
        for ch = 1:nChannels
            [psd, freqs] = pwelch(EEG.data(ch, :), window, ...
                                  noverlap, nfft, EEG.srate);
            if ch == 1
                psd_all = zeros(nChannels, length(psd));
            end
            psd_all(ch, :) = psd;
        end

        % Average PSD across channels
        mean_psd = mean(psd_all, 1);

        % Compute mean power in each frequency band
        bandPowers = struct();
        bandNames = fieldnames(freqBands);
        for b = 1:length(bandNames)
            band = freqBands.(bandNames{b});
            idx = find(freqs >= band(1) & freqs <= band(2));
            if isempty(idx)
                power = NaN;
            else
                % Mean power density in the band (uV^2/Hz)
                power = mean(mean_psd(idx));
            end
            bandPowers.(bandNames{b}) = power;
        end

        % Add to results table
        row = table({subjID}, bandPowers.delta, bandPowers.theta, ...
                    bandPowers.alpha, bandPowers.beta, ...
                    'VariableNames', ...
                    {'subject', 'delta', 'theta', 'alpha', 'beta'});
        results = [results; row];

    catch ME
        fprintf('Error processing %s: %s\n', subjID, ME.message);

        % Add a placeholder row with NaN values
        row = table({subjID}, NaN, NaN, NaN, NaN, ...
                    'VariableNames', ...
                    {'subject', 'delta', 'theta', 'alpha', 'beta'});
        results = [results; row];
    end
end

% Save results
writetable(results, outputFile);
fprintf('Results saved to: %s\n', outputFile);

% Close EEGLAB
eeglab('close');