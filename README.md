FacialExpressionDetector
========================

Contents:
- train_expression_cnn.m     : Training script. Trains a lightweight CNN and saves trainedExpressionNet.mat
- test_expression_image.m    : Test script. Loads trained model and classifies a selected image.
- dataset/                   : Place your image folders here (happy, sad, angry, surprise, neutral)
- trainedExpressionNet.mat   : (created after training)
- project_description.pdf    : One-page project summary for submission

How to use:
1. Put your images in dataset/happy, dataset/sad, dataset/angry, dataset/surprise, dataset/neutral.
   Aim for at least 50 images per class (more for better accuracy).
2. Open MATLAB and set current folder to this project directory.
3. Run `train_expression_cnn` to train the network. This will create trainedExpressionNet.mat.
4. Run `test_expression_image` to test on any image and see the predicted emotion.
5. For real-time webcam demo or transfer learning, consider adding a realtime script or using pretrained networks.

Notes:
- Requires Deep Learning Toolbox. Computer Vision Toolbox is optional (for face detection).
- Training on CPU may be slow; use GPU if available.
- The training settings are conservative for demonstration. You can increase MaxEpochs and augment the dataset for better results.
