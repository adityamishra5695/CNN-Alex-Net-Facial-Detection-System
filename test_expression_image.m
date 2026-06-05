% REAL-TIME FACIAL EXPRESSION DETECTOR
% This program loads the trained model (AlexNet) and runs it on the webcam.
% It shows all 5 emotion percentages.
% UPDATE: Increased percentage font size
clc; 
clear; 
close all;

%% Step 1: Load Model and Face Detector
disp('Loading trained network (trainedExpressionNet.mat)...');
if ~exist('trainedExpressionNet.mat', 'file')
    error('trainedExpressionNet.mat not found. Please run train_with_alexnet.m first.');
end
load('trainedExpressionNet.mat', 'trainedNet');

% Get info from the model
inputSize = trainedNet.Layers(1).InputSize(1:2);
classNames = trainedNet.Layers(end).Classes;
disp('Model classes:');
disp(classNames);
fprintf('Model input size: %d x %d\n', inputSize(1), inputSize(2));

try
    faceDetector = vision.CascadeObjectDetector();
catch ME
    disp('Error creating face detector.');
    disp('Please ensure the Computer Vision Toolbox is installed.');
    rethrow(ME);
end

%% Step 2: Setup Webcam
disp('Opening webcam...');
try
    cam = webcam();
catch ME
    disp('Error opening webcam.');
    disp('Please ensure a webcam is connected and MATLAB has access.');
    rethrow(ME);
end

%% Step 3: Setup Figure Window
hFig = figure;
hFig.Name = 'Real-Time AlexNet Expression Detector';
disp('Starting real-time detection. Close the figure window to stop.');

%% Step 4: Real-Time Detection Loop
while ishandle(hFig)
    
    % 1. Acquire a single frame
    frame = snapshot(cam);
    
    % 2. Detect faces
    bboxes = faceDetector(frame);
    
    % 3. Process each detected face
    if ~isempty(bboxes)
        
        for i = 1:size(bboxes, 1)
            % --- Preprocessing ---
            face = imcrop(frame, bboxes(i,:));
            imgResized = imresize(face, inputSize);
            
            % Handle grayscale images if detected
            if size(imgResized, 3) == 1
                imgResized = cat(3, imgResized, imgResized, imgResized);
            end
            
            [label, scores] = classify(trainedNet, imgResized);
            
            % --- Create Multi-line Label (All Percentages) ---
            labelText = cell(numel(classNames), 1);
            for c = 1:numel(classNames)
                labelText{c} = sprintf('%s: %.1f%%', string(classNames(c)), scores(c) * 100);
            end
            labelString = strjoin(labelText, '\n');
            
            % --- Annotate Frame ---
            frame = insertShape(frame, 'Rectangle', bboxes(i,:), ...
                'LineWidth', 3, 'Color', 'yellow');
            
            position = [bboxes(i, 1), bboxes(i, 2) + bboxes(i, 4) + 5]; % [x, y_bottom + 5]
            
            frame = insertText(frame, position, labelString, ...
                'FontSize', 14, 'BoxColor', 'black', 'TextColor', 'white', ...
                'AnchorPoint', 'LeftTop');
        end
    end
    
    % 6. Display the annotated frame
    imshow(frame);
    
    % Force MATLAB to update the window
    drawnow;
end

%% Step 5: Clean Up
disp('Detection stopped. Closing webcam.');
clear cam; % Release the webcam