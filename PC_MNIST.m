%% PC_MNIST
%{
    Train and test a predictive coding network on the MNIST dataset

    Number of hidden layers is fixed at 1, but you can change its width

    Currently the best working version of PC network model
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
    'n_per_label', 400, ... % number of examples per image label to include (max 400)
    'filter_width', 2 ... % 1 means no filtering
);

data_out = fun.prepare_MNIST_data(data_options);
X_train = data_out.X_train;
y_train = {data_out.y_train};
X_test = data_out.X_test;
y_test = {data_out.y_test};
labels = {data_out.labels};

%% train and test!

% --- model parameters ---
%{
---------------
Valid options |
---------------
    initial_A:
        'all -> all'
        'all -> all, no_self'
        'all -> all, no_self, BC'
        'input -> hidden -> label'
        'input -> label'
    allowed_A:
        'all'
        'no_self'
        'initial_A'
    initial_W:
        'epsilon_rand'
        'epsilon_randn'
        '0.001_randn'
%}
options = struct(...
    'activation_function', 'tanh', ...
    'max_num_epochs', 100, ... % 2e5
    'batch_size', 32, ...
    'max_inference_iter', 1e5, ...
    'hidden_layer_width', 50, ...
    'lambda', 0.00, ... % L2-regularization on W
    'lambda_L1', 0.001, ... % L1-regularization on A
    'lambda_cyclic', 10, ... % structure penalty on A
    'lambda_acausal', 0, ...
    'lambda_r', 0, ... % penalty on recurrent connections back to input
    'fix_A', true, ...
    'fix_W', false, ...
    'error_weights', [1, 1, 1], ... % null the input error
    'minimum_a', 0.00, ...
    'cutoff_a', 0.03, ...
    'optimizer_for_inference_training', 'custom', ...
    'optimizer_for_inference_prediction', 'fmincg', ...
    'optimizer_for_learning', 'adam', ... % 'fmincg_automatic', 'fmincg_manual', 'adam', 'vanilla'
    'vanilla_alpha_w', 0.001, ...
    'vanilla_alpha_a', 0.001, ...
    'adam_alpha_w', 0.010, ...
    'adam_alpha_a', 0.050, ...
    'adam_beta1', 0.900, ...
    'adam_beta2', 0.999, ...
    'adam_epsilon', 1e-8, ...
    'adam_reset_time', inf, ...
    'warmup_structure_learning', 0, ... % number of epochs to wait before A can change
    'warmup_structure_learning_penalty', 0, ... % number of additional epochs to wait before h_A can be non-zero
    'threshold_training_accuracy', 95, ... % terminate learning when training accuracy exceeds 
    'threshold_testing_accuracy', 95, ... % terminate learning when testing accuracy exceeds 
    'threshold_consecutive_epochs', 5, ... % for this many consecutive epochs
    'initial_A', 'all -> all', ...
    'initial_A_scale', 0.1, ...
    'allowed_A', 'all', ...
    'initial_W', 'epsilon_rand', ...
    'verbose', false, ...
    'plot_structure_learning_progress', false ...
);

% --- initialize model ---
rng(99995); % for repeatability
mdl = struct();

% dimensionality
mdl.module_dims = [ ...
    size(X_train, 2), ...
    repmat(options.hidden_layer_width, 1, length(labels)), ...
    cellfun(@(labels_i) length(labels_i), labels) ...
];
mdl.n_modules = length(mdl.module_dims);
if (mdl.n_modules ~= length(options.error_weights))
    error('Improperly-sized error_weights for architecture with %i modules', mdl.n_modules);
end
mdl.input_modules = 1;
mdl.output_modules = (mdl.n_modules - length(labels) + 1):mdl.n_modules;
mdl.hidden_modules = setdiff(1:mdl.n_modules, [mdl.input_modules, mdl.output_modules]);

% initial A
switch options.initial_A
    case 'all -> all'
        % all-to-all
        A_init = options.initial_A_scale * ones(mdl.n_modules);
    case 'all -> all, no_self'
        % all-to-all, no self-connections
        A_init = options.initial_A_scale * ~eye(mdl.n_modules);
    case 'all -> all, no_self, BC'
        % all-to-all, no self-connections + 'boundary conditions'
        A_init = options.initial_A_scale * ~eye(mdl.n_modules);
        A_init(:, mdl.input_modules) = 0;
        A_init(mdl.output_modules, :) = 0;
    case 'input -> hidden -> label'
        % input --> hidden layer --> label
        A_init = zeros(mdl.n_modules);
        for i = 1:length(mdl.hidden_modules)
            A_init(mdl.input_modules, mdl.hidden_modules(i)) = options.initial_A_scale;
            A_init(mdl.hidden_modules(i), mdl.output_modules(i)) = options.initial_A_scale;
        end
    case 'input -> label'
        % input --> label
        A_init = zeros(mdl.n_modules);
        for i = 1:length(mdl.output_modules)
            A_init(mdl.input_modules, mdl.output_modules(i)) = options.initial_A_scale;
        end
    otherwise
        error('invalid option for initial_A');
end

% A weights that are allowed
switch options.allowed_A
    case 'all'
        options.A_allowed = ones(mdl.n_modules);
    case 'no_self'
        options.A_allowed = 1.0 * ~eye(mdl.n_modules);
    case 'initial_A'
        options.A_allowed = 1.0 * (A_init > 0);
    otherwise
        error('invalid option for allowed_A');
end

% activation function
switch options.activation_function
    case 'linear'
        mdl.f = @(x) x;
        mdl.df = @(x) 1.0;
    case 'ReLU'
        mdl.f = @fun.ReLU;
        mdl.df = @fun.dReLU;
    case 'smoothReLU'
        mdl.f = @(x) x ./ (1 + exp(-1.0 * x));
        mdl.df = @(x) 1.0 * (x < 0) + (2.0 * (x >= 0) - 1) .* ...
                ((1 + (1 + abs(x)) .* exp(-abs(x))) ./ (1 + exp(-abs(x))) .^ 2);
    case 'logistic'
        mdl.f = @fun.logistic;
        mdl.df = @fun.dLogistic;
    case 'tanh'
        mdl.f = @fun.tanh;
        mdl.df = @fun.dTanh;
end

% initial W
W_init = cell(mdl.n_modules, mdl.n_modules);
for i = 1:mdl.n_modules
    for j = 1:mdl.n_modules
        epsilon = sqrt(6) / sqrt(mdl.module_dims(i) + mdl.module_dims(j));
        switch options.initial_W
            case 'epsilon_rand'
                W_init{i, j} = 2 * epsilon * rand(mdl.module_dims(i) + 1, mdl.module_dims(j)) - epsilon;
            case 'epsilon_randn'
                W_init{i, j} = 2 * epsilon * randn(mdl.module_dims(i) + 1, mdl.module_dims(j));
            case '0.001_randn'
                W_init{i, j} = 0.001 * randn(mdl.module_dims(i) + 1, mdl.module_dims(j));
            otherwise
                error('Invalid option for initial_W');
        end
    end
end

% vectorize parameters
w_init = fun.PC.W_cell_2_vec(W_init, mdl.module_dims);
a_init = A_init(:);
theta_init = [w_init ; a_init];

% check valid batch size
batch_size = min(max(options.batch_size, 1), size(X_train, 1));
if (batch_size ~= options.batch_size)
    fprintf('\nWarning: Batch size changed to %i because %i was invalid\n', batch_size, options.batch_size);
    options.batch_size = batch_size;
end
if strcmp(options.optimizer_for_learning, 'fmincg_automatic') && (batch_size ~= size(X_train, 1))
    error('fmincg_automatic optimizer will only work for full batch gradient descent');
end

% --- run the model ---
switch options.optimizer_for_learning
    
    case 'fmincg_automatic'
        
        [W_final, A_final, ...
            O_over_time, acc_train_over_time, acc_test_over_time, ...
            a_over_time, dOda_over_time] = ...
            fun.PC.learning_fmincg_auto(theta_init, mdl, X_train, X_test, y_train, y_test, labels, options);
        
    case 'fmincg_manual'
        
        [W_final, A_final, ...
            O_over_time, acc_train_over_time, acc_test_over_time, ...
            a_over_time, dOda_over_time] = ...
            fun.PC.learning_fmincg_manual(theta_init, mdl, X_train, X_test, y_train, y_test, labels, options);
        
    case 'vanilla'
        
        [W_final, A_final, ...
            O_over_time, acc_train_over_time, acc_test_over_time, ...
            a_over_time, dOda_over_time, ...
            w_over_time, dOdw_over_time] = ...
            fun.PC.learning_vanilla(theta_init, mdl, X_train, X_test, y_train, y_test, labels, options);

    case 'adam'

        [W_final, A_final, ...
            O_over_time, acc_train_over_time, acc_test_over_time, ...
            a_over_time, dOda_over_time, ...
            w_over_time, dOdw_over_time] = ...
            fun.PC.learning_adam(theta_init, mdl, X_train, X_test, y_train, y_test, labels, options);

end

fprintf('\nDone.\n');

% --- plot: classification accuracy ---
fig = figure(1); clf; hold all; 
fig.Position(3:4) = [810, 550];
title('Classification accuracy');
plot(acc_train_over_time, ':b', 'linewidth', 2);
plot(acc_test_over_time, 'b', 'linewidth', 2);
yline(100 / length(labels{1}), ':k');
legend({'Training', 'Testing'}, 'location', 'northeastoutside');
xlabel('Training epoch');
ylabel('Class-balanced accuracy');
xlim([1, length(acc_train_over_time)]);
ylim([0, 100]);
set(gca, 'tickdir', 'out', 'color', 'none', 'box', 'off', 'fontsize', 14);
    
%% additional plots
% --- plot: inference ---
i_data = 600;
% W = W_init;
% A = A_init;
W = W_final;
A = A_final;
optimizer_for_training = 'custom'; % 'custom', 'fmincg'
optimizer_for_prediction = 'custom';

% --- training ---
% zero initial values
x = cell(1, length(mdl.module_dims));
for i = 1:length(mdl.module_dims)
    x{i} = zeros(mdl.module_dims(i), 1);
end

% set external vertices
x{1} = reshape(X_train(i_data, :), [], 1);
x{end} = 1.0 * (y_train{1}(i_data) == labels{1});
fixed_modules = [1, length(mdl.module_dims)];

% INFERENCE (for fixed weights, update x)
switch optimizer_for_training
    case 'custom'
        [~, ~, ~, x_over_time, F_over_time, dFdx_over_time] = ...
            fun.PC.inference_custom(x, fixed_modules, W, A, mdl, options);
    case 'fmincg'
        [~, ~, ~, x_over_time, F_over_time, dFdx_over_time] = ...
            fun.PC.inference_fmincg(x, fixed_modules, W, A, mdl, options);
end
mu_over_time = x_over_time;
e_over_time = x_over_time;
for t = 1:length(x_over_time)
    x = x_over_time{t};
    mu = x;
    e = x;
    for i = 1:length(mdl.module_dims)
        mu_i = zeros(mdl.module_dims(i), 1);
        for j = 1:length(mdl.module_dims)
            f_tilde = [1 ; mdl.f(x{j})]; 
            mu_i = mu_i + A(j, i) * W{j, i}' * f_tilde;
        end
        mu{i} = mu_i;
        e{i} = options.error_weights(i) * (x{i} - mu{i});
    end
    mu_over_time{t} = mu;
    e_over_time{t} = e;
end

% disp('Training:');
% disp('F = ');
% disp(F_over_time(end));
% disp('norm(dFdx) = ');
% disp(norm(vertcat(dFdx_over_time{end}{:})));

fig = figure(2); clf; sgtitle('Training example after learning');
fig.Position(3:4) = [560, 750];
% xs
subplot(3, 2, 1); hold all; title('x');
plot_trace = cell2mat(cellfun(@(x_t) x_t{1}, x_over_time, 'UniformOutput', 0));
for iNode = 1:size(plot_trace, 1)
    plot(plot_trace(iNode, :), 'linewidth', 2);
end
set(gca, 'tickdir', 'out', 'color', 'none', 'box', 'off');
subplot(3, 2, 3); hold all;
plot_trace = cell2mat(cellfun(@(x_t) x_t{2}, x_over_time, 'UniformOutput', 0));
for iNode = 1:size(plot_trace, 1)
    plot(plot_trace(iNode, :), 'linewidth', 2);
end
set(gca, 'tickdir', 'out', 'color', 'none', 'box', 'off');
subplot(3, 2, 5); hold all;
plot_trace = cell2mat(cellfun(@(x_t) x_t{3}, x_over_time, 'UniformOutput', 0));
for iNode = 1:size(plot_trace, 1)
    plot(plot_trace(iNode, :), 'linewidth', 2);
end
set(gca, 'tickdir', 'out', 'color', 'none', 'box', 'off');
% mus
subplot(3, 2, 2); hold all; title('\mu');
plot_trace = cell2mat(cellfun(@(mu_t) mu_t{1}, mu_over_time, 'UniformOutput', 0));
for iNode = 1:size(plot_trace, 1)
    plot(plot_trace(iNode, :), 'linewidth', 2);
end
set(gca, 'tickdir', 'out', 'color', 'none', 'box', 'off');
subplot(3, 2, 1);
subplot(3, 2, 4); hold all;
plot_trace = cell2mat(cellfun(@(mu_t) mu_t{2}, mu_over_time, 'UniformOutput', 0));
for iNode = 1:size(plot_trace, 1)
    plot(plot_trace(iNode, :), 'linewidth', 2);
end
set(gca, 'tickdir', 'out', 'color', 'none', 'box', 'off');
subplot(3, 2, 6); hold all;
plot_trace = cell2mat(cellfun(@(mu_t) mu_t{3}, mu_over_time, 'UniformOutput', 0));
for iNode = 1:size(plot_trace, 1)
    plot(plot_trace(iNode, :), 'linewidth', 2);
end
set(gca, 'tickdir', 'out', 'color', 'none', 'box', 'off');
for i_row = 1:3
    subplot(3, 2, 2 * (i_row - 1) + 1);
    y_lim_x = ylim();
    subplot(3, 2, 2 * i_row);
    y_lim_mu = ylim();
    y_lim = [min(y_lim_x(1), y_lim_mu(1)), max(y_lim_x(2), y_lim_mu(2))];
    ylim(y_lim);
    subplot(3, 2, 2 * (i_row - 1) + 1);
    ylim(y_lim);
end

% --- prediction ---
% zero initial values
x = cell(1, length(mdl.module_dims));
for i = 1:length(mdl.module_dims)
    x{i} = zeros(mdl.module_dims(i), 1);
end

% set external vertices
x{1} = reshape(X_train(i_data, :), [], 1);
fixed_modules = 1;

% INFERENCE (for fixed weights, update x)
switch optimizer_for_prediction
    case 'custom'
        [~, ~, ~, x_over_time, F_over_time, dFdx_over_time] = ...
            fun.PC.inference_custom(x, fixed_modules, W, A, mdl, options);
    case 'fmincg'
        [~, ~, ~, x_over_time, F_over_time, dFdx_over_time] = ...
            fun.PC.inference_fmincg(x, fixed_modules, W, A, mdl, options);
end
mu_over_time = x_over_time;
e_over_time = x_over_time;
for t = 1:length(x_over_time)
    x = x_over_time{t};
    mu = x;
    e = x;
    for i = 1:length(mdl.module_dims)
        mu_i = zeros(mdl.module_dims(i), 1);
        for j = 1:length(mdl.module_dims)
            f_tilde = [1 ; mdl.f(x{j})]; 
            mu_i = mu_i + A(j, i) * W{j, i}' * f_tilde;
        end
        mu{i} = mu_i;
        e{i} = options.error_weights(i) * (x{i} - mu{i});
    end
    mu_over_time{t} = mu;
    e_over_time{t} = e;
end

% disp('Prediction:');
% disp('F = ');
% disp(F_over_time(end));
% disp('norm(dFdx) = ');
% disp(norm(vertcat(dFdx_over_time{end}{:})));

fig = figure(3); clf; sgtitle('Prediction example after learning');
fig.Position(3:4) = [560, 750];
% xs
subplot(3, 2, 1); hold all; title('x');
plot_trace = cell2mat(cellfun(@(x_t) x_t{1}, x_over_time, 'UniformOutput', 0));
for iNode = 1:size(plot_trace, 1)
    plot(plot_trace(iNode, :), 'linewidth', 2);
end
set(gca, 'tickdir', 'out', 'color', 'none', 'box', 'off');
subplot(3, 2, 3); hold all;
plot_trace = cell2mat(cellfun(@(x_t) x_t{2}, x_over_time, 'UniformOutput', 0));
for iNode = 1:size(plot_trace, 1)
    plot(plot_trace(iNode, :), 'linewidth', 2);
end
set(gca, 'tickdir', 'out', 'color', 'none', 'box', 'off');
subplot(3, 2, 5); hold all;
plot_trace = cell2mat(cellfun(@(x_t) x_t{3}, x_over_time, 'UniformOutput', 0));
for iNode = 1:size(plot_trace, 1)
    plot(plot_trace(iNode, :), 'linewidth', 2);
end
set(gca, 'tickdir', 'out', 'color', 'none', 'box', 'off');
% mus
subplot(3, 2, 2); hold all; title('\mu');
plot_trace = cell2mat(cellfun(@(mu_t) mu_t{1}, mu_over_time, 'UniformOutput', 0));
for iNode = 1:size(plot_trace, 1)
    plot(plot_trace(iNode, :), 'linewidth', 2);
end
set(gca, 'tickdir', 'out', 'color', 'none', 'box', 'off');
subplot(3, 2, 4); hold all;
plot_trace = cell2mat(cellfun(@(mu_t) mu_t{2}, mu_over_time, 'UniformOutput', 0));
for iNode = 1:size(plot_trace, 1)
    plot(plot_trace(iNode, :), 'linewidth', 2);
end
set(gca, 'tickdir', 'out', 'color', 'none', 'box', 'off');
subplot(3, 2, 6); hold all;
plot_trace = cell2mat(cellfun(@(mu_t) mu_t{3}, mu_over_time, 'UniformOutput', 0));
for iNode = 1:size(plot_trace, 1)
    plot(plot_trace(iNode, :), 'linewidth', 2);
end
set(gca, 'tickdir', 'out', 'color', 'none', 'box', 'off');
for i_row = 1:3
    subplot(3, 2, 2 * (i_row - 1) + 1);
    y_lim_x = ylim();
    subplot(3, 2, 2 * i_row);
    y_lim_mu = ylim();
    y_lim = [min(y_lim_x(1), y_lim_mu(1)), max(y_lim_x(2), y_lim_mu(2))];
    ylim(y_lim);
    subplot(3, 2, 2 * (i_row - 1) + 1);
    ylim(y_lim);
end

fig = figure(4); clf; sgtitle('Prediction example after learning');
fig.Position(3:4) = [1850, 450];
subplot_width = 2 * length(labels) + 3;
subplot_grid = reshape(1:(subplot_width * length(labels)), subplot_width, length(labels))';

inds = subplot_grid(:, 1:length(labels));
subplot(size(subplot_grid, 1), size(subplot_grid, 2), inds(:)'); hold all;
X_original = data_out.X_original(data_out.train_inds(i_data), :);
imagesc(reshape(X_original, sqrt(length(X_original)), sqrt(length(X_original))));
xlim([0.5, 20.5]); ylim([0.5, 20.5]);
xticks([]); yticks([]); axis square;
title('Original data');
set(gca, 'ydir', 'reverse', 'color', 'none', 'box', 'off', 'fontsize', 14); 

inds = subplot_grid(:, (length(labels) + 1):(2 * length(labels)));
subplot(size(subplot_grid, 1), size(subplot_grid, 2), inds(:)'); hold all;
imagesc(reshape(x_over_time{end}{1}, 10, 10));
xlim([0.5, 10.5]); ylim([0.5, 10.5]);
xticks([]); yticks([]); axis square;
title('x^{(1)}');
set(gca, 'ydir', 'reverse', 'color', 'none', 'box', 'off', 'fontsize', 14); 

inds = subplot_grid(:, (end - 1):end);
subplot(size(subplot_grid, 1), size(subplot_grid, 2), inds(:)');
barh(labels{1}, x_over_time{end}{end});
title('x^{(3) *}');
set(gca, 'tickdir', 'out', 'color', 'none', 'box', 'off', 'fontsize', 14); 
    
% plot: structure learning
fig = figure(5); clf; sgtitle('Structure learning');
fig.Position(3:4) = [965, 825];
count = 0;
for i = 1:length(mdl.module_dims)
    for j = 1:length(mdl.module_dims)
        count = count + 1;
        ind = sub2ind([length(mdl.module_dims), length(mdl.module_dims)], i, j);
        subplot(length(mdl.module_dims), length(mdl.module_dims), count);
        plot(a_over_time(ind, :), 'linewidth', 2);
        ylim([0, 1]);
        xlim([1, size(a_over_time, 2)]);
        title(sprintf('a^{(%i \\rightarrow %i)}', i, j));
        set(gca, 'tickdir', 'out', 'color', 'none', 'box', 'off');
    end
end

% plot: final structure
if options.fix_A
    fig = figure(6); clf; sgtitle('Fixed structure');
    fig.Position(3:4) = [790, 700];
    A_graph = digraph(A_final .* (A_final >= options.cutoff_a));
    line_widths = 3 * A_graph.Edges.Weight / max(A_graph.Edges.Weight); 
    plot(A_graph, ...
        'Layout', 'layered', ...
        'NodeLabel', {'Input', 'Hidden', 'Label'}, ...
        'EdgeLabel', arrayfun(@(weight) sprintf('%.2f', weight), A_graph.Edges.Weight, 'UniformOutput', 0), ...
        'LineWidth', line_widths, ...
        'MarkerSize', 30, ...
        'ArrowSize', 15, ...
        'NodeFontSize', 14, ...
        'EdgeFontSize', 12, ...
        'EdgeLabelColor', 'b', ...
        'NodeColor', [0.5, 0.5, 0.5], ...
        'EdgeColor', 'b');
    set(gca, 'color', 'none');
else
    fig = figure(6); clf; sgtitle('Initial structure');
    fig.Position(3:4) = [790, 700];
    A_graph = digraph(A_init);
    line_widths = 3 * A_graph.Edges.Weight / max(A_graph.Edges.Weight); 
    plot(A_graph, ...
        'Layout', 'layered', ...
        'NodeLabel', {'Input', 'Hidden', 'Label'}, ...
        'EdgeLabel', arrayfun(@(weight) sprintf('%.2f', weight), A_graph.Edges.Weight, 'UniformOutput', 0), ...
        'LineWidth', line_widths, ...
        'MarkerSize', 30, ...
        'ArrowSize', 15, ...
        'NodeFontSize', 14, ...
        'EdgeFontSize', 12, ...
        'EdgeLabelColor', 'b', ...
        'NodeColor', [0.5, 0.5, 0.5], ...
        'EdgeColor', 'b');
    set(gca, 'color', 'none');
    
    fig = figure(7); clf; sgtitle('Learned structure');
    fig.Position(3:4) = [790, 700];
    A_graph = digraph(A_final .* (A_final >= options.cutoff_a));
    line_widths = 3 * A_graph.Edges.Weight / max(A_graph.Edges.Weight); 
    plot(A_graph, ...
        'Layout', 'layered', ...
        'NodeLabel', {'Input', 'Hidden', 'Label'}, ...
        'EdgeLabel', arrayfun(@(weight) sprintf('%.2f', weight), A_graph.Edges.Weight, 'UniformOutput', 0), ...
        'LineWidth', line_widths, ...
        'MarkerSize', 30, ...
        'ArrowSize', 15, ...
        'NodeFontSize', 14, ...
        'EdgeFontSize', 12, ...
        'EdgeLabelColor', 'b', ...
        'NodeColor', [0.5, 0.5, 0.5], ...
        'EdgeColor', 'b');
    set(gca, 'color', 'none');
end

% plot: weight distributions
fig = figure(8); clf; sgtitle('W distributions');
fig.Position(3:4) = [1225, 925];
count = 0;
max_lim = 0;
for i = 1:length(mdl.module_dims)
    for j = 1:length(mdl.module_dims)
        count = count + 1;
        subplot(length(mdl.module_dims), length(mdl.module_dims), count); hold all;
        histogram(W_init{i, j}(2:end, :), 'binwidth', 0.04);
        histogram(W_final{i, j}(2:end, :), 'binwidth', 0.04);
        legend({'Initial', 'Final'});
        title(sprintf('W^{(%i \\rightarrow %i)}', i, j));
        set(gca, 'tickdir', 'out', 'color', 'none', 'box', 'off');
        max_lim = max(max_lim, max(abs(xlim())));
    end
end
count = 0;
for i = 1:length(mdl.module_dims)
    for j = 1:length(mdl.module_dims)
        count = count + 1;
        subplot(length(mdl.module_dims), length(mdl.module_dims), count);
        xlim([-max_lim, max_lim]);
    end
end

% plot: bias distributions
fig = figure(9); clf; sgtitle('b distributions');
fig.Position(3:4) = [1225, 925];
count = 0;
max_lim = 0;
for i = 1:length(mdl.module_dims)
    for j = 1:length(mdl.module_dims)
        count = count + 1;
        subplot(length(mdl.module_dims), length(mdl.module_dims), count); hold all;
        histogram(W_init{i, j}(1, :), 'binwidth', 0.04);
        histogram(W_final{i, j}(1, :), 'binwidth', 0.04);
        legend({'Initial', 'Final'});
        title(sprintf('b^{(%i \\rightarrow %i)}', i, j));
        set(gca, 'tickdir', 'out', 'color', 'none', 'box', 'off');
        max_lim = max(max_lim, max(abs(xlim())));
    end
end
count = 0;
for i = 1:length(mdl.module_dims)
    for j = 1:length(mdl.module_dims)
        count = count + 1;
        subplot(length(mdl.module_dims), length(mdl.module_dims), count);
        xlim([-max_lim, max_lim]);
    end
end

% plot: training diagnostics
u_a_over_time = diff(a_over_time')';
alignment_a_over_time = NaN(1, size(u_a_over_time, 2));
for t = 1:size(u_a_over_time, 2)
    dOda = dOda_over_time(:, t);
    u_a = u_a_over_time(:, t);
    alignment_a = (u_a' * dOda) / norm(u_a) / norm(dOda);
    alignment_a_over_time(t) = alignment_a;
end

if exist('dOdw_over_time', 'var')
    u_w_over_time = diff(w_over_time')';
    alignment_w_over_time = NaN(1, size(u_w_over_time, 2));
    for t = 1:size(u_w_over_time, 2)
        dOdw = dOdw_over_time(:, t);
        u_w = u_w_over_time(:, t);
        alignment_w = (u_w' * dOdw) / norm(u_w) / norm(dOdw);
        alignment_w_over_time(t) = alignment_w;
    end
end

fig = figure(10); clf; sgtitle('Learning diagnostics');
fig.Position(3:4) = [810, 1055];
subplot(4, 2, 1:2);
plot(O_over_time, 'linewidth', 2);
title('O');
set(gca, 'tickdir', 'out', 'color', 'none', 'box', 'off', 'fontsize', 14);
subplot(4, 2, 3);
if exist('dOdw_over_time', 'var')
    plot(arrayfun(@(t) norm(dOdw_over_time(:, t)), 1:size(dOdw_over_time, 2)), 'linewidth', 2);
    xlim([1, size(dOdw_over_time, 2)]);
    title('norm(dO/dw)');
end
set(gca, 'tickdir', 'out', 'color', 'none', 'box', 'off', 'fontsize', 14);
subplot(4, 2, 4);
plot(arrayfun(@(t) norm(dOda_over_time(:, t)), 1:size(dOda_over_time, 2)), 'linewidth', 2);
xlim([1, size(dOda_over_time, 2)]);
title('norm(dO/da)');
set(gca, 'tickdir', 'out', 'color', 'none', 'box', 'off', 'fontsize', 14);
subplot(4, 2, 5);
if exist('dOdw_over_time', 'var')
    plot(arrayfun(@(t) norm(u_w_over_time(:, t)), 1:size(u_w_over_time, 2)), 'linewidth', 2);
    xlim([1, size(u_w_over_time, 2)]);
    title('norm(u_w)');
end
set(gca, 'tickdir', 'out', 'color', 'none', 'box', 'off', 'fontsize', 14);
subplot(4, 2, 6);
plot(arrayfun(@(t) norm(u_a_over_time(:, t)), 1:size(u_a_over_time, 2)), 'linewidth', 2);
xlim([1, size(u_a_over_time, 2)]);
title('norm(u_a)');
set(gca, 'tickdir', 'out', 'color', 'none', 'box', 'off', 'fontsize', 14);
subplot(4, 2, 7);
if exist('dOdw_over_time', 'var')
    plot(alignment_w_over_time, 'linewidth', 2);
    xlim([1, length(alignment_w_over_time)]);
    title('cos(angle(u_w, dO/dw))');
end
ylim([-1, 1]);
set(gca, 'tickdir', 'out', 'color', 'none', 'box', 'off', 'fontsize', 14);
subplot(4, 2, 8);
plot(alignment_a_over_time, 'linewidth', 2);
xlim([1, length(alignment_a_over_time)]);
title('cos(angle(u_a, dO/da))');
ylim([-1, 1]);
set(gca, 'tickdir', 'out', 'color', 'none', 'box', 'off', 'fontsize', 14);
