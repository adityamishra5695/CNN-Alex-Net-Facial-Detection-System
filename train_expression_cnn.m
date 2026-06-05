% Facial Expression Detector - Training & Evaluation Script
% This script trains a new model using transfer learning.
% E-X-T-E-N-D-E-D: It now evaluates the model and generates all plots.

clc; 
clear; 
close all;

%% Step 1: Load Pre-trained AlexNet
disp('Loading pre-trained AlexNet...');
try
    net = alexnet;
catch ME
    disp('Error: Could not load AlexNet.');
    disp('Please install the "Deep Learning Toolbox Model for AlexNet Network" Add-On.');
    rethrow(ME);
end
inputSize = net.Layers(1).InputSize;
disp(['AlexNet input size: ', num2str(inputSize(1:2))]);

%% Step 2: Load Your Dataset
imds = imageDatastore('dataset', ...
    'IncludeSubfolders', true, ...
    'LabelSource', 'foldernames');
disp('📊 Dataset Class Distribution:');
countEachLabel(imds)
classNames = categories(imds.Labels); % <-- Get class names
numClasses = numel(classNames);

%% Step 3: Split Data (80% Train, 20% Validation)
[imdsTrain, imdsValidation] = splitEachLabel(imds, 0.8, 'randomized');

%% Step 4: Define Augmentation (Resizing to AlexNet's input)
imageAugmenter = imageDataAugmenter( ...
    'RandRotation', [-20, 20], ...
    'RandXTranslation', [-3 3], ...
    'RandYTranslation', [-3 3], ...
    'RandXReflection', true, ...
    'RandScale', [0.9, 1.1]);

% Create augmented datastores
augimdsTrain = augmentedImageDatastore(inputSize(1:2), imdsTrain, ...
    'DataAugmentation', imageAugmenter, ...
    'ColorPreprocessing', 'gray2rgb'); % AlexNet needs 3 channels
augimdsValidation = augmentedImageDatastore(inputSize(1:2), imdsValidation, ...
    'ColorPreprocessing', 'gray2rgb');

%% Step 5: Replace Final Layers for Transfer Learning
disp('Modifying network for transfer learning...');
lgraph = layerGraph(net);
newLayers = [
    fullyConnectedLayer(numClasses, 'Name', 'fc_new_class', 'WeightLearnRateFactor', 10, 'BiasLearnRateFactor', 10)
    softmaxLayer('Name', 'softmax_new')
    classificationLayer('Name', 'output_new')
];
lgraph = replaceLayer(lgraph, 'fc8', newLayers(1));
lgraph = replaceLayer(lgraph, 'prob', newLayers(2));
lgraph = replaceLayer(lgraph, 'output', newLayers(3));

%% Step 6: Training Options for Transfer Learning
options = trainingOptions('adam', ...
    'MiniBatchSize', 32, ...
    'MaxEpochs', 10, ...
    'InitialLearnRate', 1e-4, ...
    'Shuffle', 'every-epoch', ...
    'ValidationData', augimdsValidation, ...
    'ValidationFrequency', 30, ...
    'Verbose', false, ...
    'Plots', 'training-progress'); % <-- This generates the "Accuracy Graph"

%% Step 7: Train Network
disp('🚀 Training (fine-tuning) AlexNet... This may take time.');
trainedNet = trainNetwork(augimdsTrain, lgraph, options);

%% Step 8: Save Model
save('trainedExpressionNet.mat', 'trainedNet');
disp('✅ AlexNet transfer learning complete! New model saved as trainedExpressionNet.mat');

%% Step 9: Evaluate Model and Plot Metrics (NEW)
disp('📊 Evaluating model and generating plots...');

% We must classify the validation data *after* training
% Use augimdsValidation to ensure images are resized
[Y_pred, scores] = classify(trainedNet, augimdsValidation);

% Get the true labels from the original validation set
Y_true = imdsValidation.Labels;

% --- 1. Overall Accuracy ---
accuracy = mean(Y_pred == Y_true);
fprintf('Overall Validation Accuracy: %.2f%%\n', accuracy * 100);

% --- 2. Confusion Matrix ---
figure('Name', 'Evaluation: Confusion Matrix');
confusionchart(Y_true, Y_pred);
title(sprintf('Validation Confusion Matrix (Accuracy: %.2f%%)', accuracy * 100));

% --- 3. ROC Curves (One-vs-All) ---
figure('Name', 'Evaluation: ROC Curves (One-vs-All)');
hold on;
for i = 1:numel(classNames)
    % Create binary labels: 1 for the current class, 0 for all others
    Y_test_binary = (Y_true == classNames(i));
    
    % Get the prediction score for the current class
    class_scores = scores(:, i);
    
    % Calculate ROC curve points
    [X_roc, Y_roc, ~, AUC_roc] = perfcurve(Y_test_binary, class_scores, true);
    
    % Plot the curve
    plot(X_roc, Y_roc, 'LineWidth', 2, 'DisplayName', sprintf('%s (AUC = %.3f)', classNames(i), AUC_roc));
end
xlabel('False Positive Rate');
ylabel('True Positive Rate');
title('ROC Curves (One-vs-All)');
legend('show', 'Location', 'southeast');
grid on;
hold off;

% --- 4. Precision-Recall Curves (One-vs-All) ---
figure('Name', 'Evaluation: Precision-Recall Curves (One-vs-All)');
hold on;
for i = 1:numel(classNames)
    % Create binary labels: 1 for the current class, 0 for all others
    Y_test_binary = (Y_true == classNames(i));
    
    % Get the prediction score for the current class
    class_scores = scores(:, i);
    
    % Calculate PR curve points
    [X_pr, Y_pr, ~, AUC_pr] = perfcurve(Y_test_binary, class_scores, true, 'XCrit', 'Recall', 'YCrit', 'Precision');
    
    % Plot the curve
    plot(X_pr, Y_pr, 'LineWidth', 2, 'DisplayName', sprintf('%s (AUC = %.3f)', classNames(i), AUC_pr));
end
xlabel('Recall');
ylabel('Precision');
title('Precision-Recall Curves (One-vs-All)');
legend('show', 'Location', 'best');
grid on;
hold off;

disp('All evaluation plots generated.');