%% MLP_MNIST
%{
    Train and test a multi-layer perceptron on the MNIST dataset
    
    9/30/24
%}

%% clear
clearvars; close all; clc;
addpath(pwd);

%% dataset preparation
% parameters
data_options = struct( ...
    'test_frac', 0.2, ... % fraction of data to use for held-out test set
    'z_score', true, ... % z-score the data?
    'image_labels', [4, 7], ... % image labels to include (1 through 10, with 10 actually indicating 0)
    'n_per_label', 400, ... % numer of examples per image label to include (max 400)
    'filter_width', 2 ... % 1 means no filtering
);

data_out = fun.prepare_MNIST_data(data_options);
X_train = data_out.X_train;
y_train = data_out.y_train;
X_test = data_out.X_test;
y_test = data_out.y_test;
labels = data_out.labels;

%% visualize the data (PCA)
[coeff, score, latent] = pca(X_train);

figure(1); clf; hold all;
colors = rand(length(labels), 3);
for i = 1:length(labels)
    chunk_training = score(y_train == labels(i), 1:2);
    plot(chunk_training(:, 1), chunk_training(:, 2), '.', 'color', colors(i, :));
    chunk_testing = X_test(y_test == labels(i), :) * coeff';
    plot(chunk_testing(:, 1), chunk_testing(:, 2), 'o', 'color', colors(i, :));
end
xlabel('PC1');
ylabel('PC2');
title(sprintf('%.1f%% variance explained', 100 * sum(latent(1:2)) / sum(latent)));
set(gca, 'tickdir', 'out', 'color', 'none', 'box', 'off', 'fontsize', 14);

%% minimum distance classifier for comparison
centroids = cell2mat(arrayfun(@(x) mean(X_train(y_train == x, :), 1), labels, 'UniformOutput', 0));
score_vec = zeros(length(labels), 1);
for i_ex = 1:size(X_test, 1)
    d = arrayfun(@(i_cent) sqrt(sum((X_test(i_ex, :) - centroids(i_cent, :)) .^ 2)), 1:size(centroids, 1));
    [~, ind] = min(d);
    if (y_test(i_ex) == labels(ind))
        score_vec = score_vec + 1.0 * (labels == labels(ind));
    end
end
n_labels_test = arrayfun(@(label) sum(label == y_test), labels);
acc = mean(score_vec ./ n_labels_test);

figure(2); clf; hold all;
bar(100 * acc, 'g');
yline(100 / length(labels), ':k', 'linewidth', 2);
ylim([0, 100]);
ylabel('Test accuracy [%]');
xticks([]);
title('Minimum distance classifier');
set(gca, 'tickdir', 'out', 'color', 'none', 'box', 'off', 'fontsize', 14);

%% train and test!
%{
---------------
Valid options |
---------------
    hidden_layers_widths:
        a vector with length equal to the number of hidden layers
        individual entries are the number of units in that hidden layer
        e.g. 50 or [50] means 1 hidden layer of width 50
    activation_funs:
        a cell with length equal to length of hidden_layers_widths + 2
        individual entries:
            'linear'
            'tanh'
            'logistic'
            'ReLU'
        {'linear', 'logistic', 'logistic'} is how I was taught
        {'tanh', 'tanh', 'linear'} is more similar to the PC network
    loss_fun:
        'MCCE'
            multi-class cross-entropy
            (this is how I was taught)
        'CCE'
            categorical cross-entropy
        'MSE'
            mean-squared error
            (this is more similar to the PC network)
    initial_W:
        'epsilon_rand'
        'epsilon_randn'
        '0.001_randn'
    optimizer:
        'adam'
        'fmincg_automatic'
%}

% --- model parameters ---
options = struct();
options.hidden_layers_widths = 50;
options.activation_funs = {'tanh', 'tanh', 'linear'};
options.loss_fun = 'MSE';
options.lambda = 0.6; % L2 penalty on weights (hyperparameter)
options.initial_W = 'epsilon_rand';
options.batch_size = size(X_train, 1); % the gradient is averaged over a batch before an update
options.max_num_epochs = 1000; % in each epoch, the model sees the entire dataset once 
options.optimizer = 'adam'; % 'fmincg_automatic', 'adam'
options.adam_alpha = 0.010;
options.adam_beta1 = 0.900;
options.adam_beta2 = 0.999;
options.adam_epsilon = 1e-8;
options.adam_reset_time = inf;
options.threshold_training_accuracy = 95;
options.threshold_testing_accuracy = 95;
options.threshold_consecutive_epochs = 5;

% --- initialize model ---
rng(99995); % for repeatability

% dimensionality
module_dims = [size(X_train, 2), options.hidden_layers_widths, length(labels)];
if length(options.activation_funs) ~= length(module_dims)
    error('Wrong number of activation functions specified for architecture with %i layers', length(module_dims));
end

% initialize parameters
W_init = cell(1, length(module_dims) - 1);
for i = 1:(length(module_dims) - 1)
    epsilon = sqrt(6) / sqrt(module_dims(i) + module_dims(i + 1));
    switch options.initial_W
        case 'epsilon_rand'
            W_init{i} = 2 * epsilon * rand(module_dims(i) + 1, module_dims(i + 1)) - epsilon;
        case 'epsilon_randn'
            W_init{i} = 2 * epsilon * randn(module_dims(i) + 1, module_dims(i + 1));
        case '0.001_randn'
            W_init{i} = 0.001 * randn(module_dims(i) + 1, module_dims(i + 1));
        otherwise
            error('Invalid option for initial_W');
    end
end

% vectorize parameters
w_init = cell2mat(arrayfun(@(i) W_init{i}(:), (1:length(W_init))', 'UniformOutput', 0));

% check valid batch size
batch_size = min(max(options.batch_size, 1), size(X_train, 1));
if (batch_size ~= options.batch_size)
    fprintf('\nWarning: Batch size changed to %i because %i was invalid\n', batch_size, options.batch_size);
    options.batch_size = batch_size;
end
if strcmp(options.optimizer, 'fmincg_automatic') && (batch_size ~= size(X_train, 1))
    error('fmincg_automatic optimizer will only work for full batch gradient descent');
end

% --- run the model ---
switch options.optimizer
    
    case 'fmincg_automatic'
        
        [w_final, ...
            O_over_time, acc_train_over_time, acc_test_over_time] = ...
            fun.MLP.learning_fmincg_automatic(w_init, module_dims, X_train, X_test, y_train, y_test, labels, options);
    
    case 'adam'
        
        [w_final, ...
            O_over_time, acc_train_over_time, acc_test_over_time] = ...
            fun.MLP.learning_adam(w_init, module_dims, X_train, X_test, y_train, y_test, labels, options);
    
end
                 
% --- plot: accuracy ---
figure(3); clf; hold all;
plot(0:(length(acc_train_over_time) - 1), acc_train_over_time, ':b', 'linewidth', 2);
plot(0:(length(acc_test_over_time) - 1), acc_test_over_time, 'b', 'linewidth', 2);
yline(1 / length(labels) * 100, ':k');
legend({'Training', 'Testing'}, 'location', 'northeastoutside');
xlabel('Training epoch');
ylabel('Class-balanced accuracy');
xlim([0, length(acc_train_over_time) - 1]);
ylim([0, 100]);
set(gca, 'tickdir', 'out', 'color', 'none', 'box', 'off', 'fontsize', 14);
drawnow;

%% plot: a learned prediction from the training set
i_data = randi([1, size(X_train, 1)]);

a = fun.MLP.prediction(w_final, module_dims, X_train(i_data, :)', options);

figure(4); clf;
for i = 1:length(a)
    subplot(length(a), 1, i); hold all; title(sprintf('a^{(%i)}', i));
    plot([0; 2], [a{i}'; a{i}'], 'linewidth', 2);
    xticks([]);
    set(gca, 'tickdir', 'out', 'color', 'none', 'box', 'off', 'fontsize', 14);
end

figure(5); clf;
subplot_width = 2 * length(labels) + 3;
subplot_grid = reshape(1:(subplot_width * length(labels)), subplot_width, length(labels))';

inds = subplot_grid(:, 1:length(labels));
subplot(size(subplot_grid, 1), size(subplot_grid, 2), inds(:)'); hold all;
imagesc(reshape(data_out.X_original(data_out.train_inds(i_data), :), 20, 20));
xlim([0.5, 20.5]); ylim([0.5, 20.5]);
xticks([]); yticks([]); axis square;
title('Original data');
set(gca, 'ydir', 'reverse', 'color', 'none', 'box', 'off', 'fontsize', 14); 

inds = subplot_grid(:, (length(labels) + 1):(2 * length(labels)));
subplot(size(subplot_grid, 1), size(subplot_grid, 2), inds(:)'); hold all;
imagesc(reshape(a{1}, sqrt(length(a{1})), sqrt(length(a{1}))));
xlim([0, sqrt(length(a{1}))] + 0.5); ylim([0, sqrt(length(a{1}))] + 0.5);
xticks([]); yticks([]); axis square;
title('a^{(1)}');
set(gca, 'ydir', 'reverse', 'color', 'none', 'box', 'off', 'fontsize', 14); 

inds = subplot_grid(:, (end - 1):end);
subplot(size(subplot_grid, 1), size(subplot_grid, 2), inds(:)');
barh(labels, a{end});
title(sprintf('a^{(%i)}', length(module_dims)));
set(gca, 'tickdir', 'out', 'color', 'none', 'box', 'off', 'fontsize', 14); 

%% plot: hidden layer filters
W_12 = reshape(w_final(1:(module_dims(2) * (module_dims(1) + 1))), module_dims(2), module_dims(1) + 1);
height_ = ceil(sqrt(module_dims(2)));
width_ = ceil(module_dims(2) / height_);
figure(6); clf; hold all;
count = 0;
for ind = 1:module_dims(2)
    count = count + 1;
    hidden_filter = W_12(ind, 2:end);
    subplot(height_, width_, count);
    imagesc(reshape(hidden_filter, sqrt(length(hidden_filter)), sqrt(length(hidden_filter))));
    xlim([0, sqrt(length(hidden_filter))] + 0.5); ylim([0, sqrt(length(hidden_filter))] + 0.5);
    xticks([]); yticks([]); axis square;
    set(gca, 'ydir', 'reverse', 'color', 'none', 'box', 'off', 'fontsize', 12);
end
sgtitle('Hidden layer filters');
