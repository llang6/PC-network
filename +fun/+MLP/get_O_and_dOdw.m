function [O, dOdw] = get_O_and_dOdw(w, ...
    module_dims, ...
    labels, ...
    X, y, ...
    options)

% reshape parameter vector into matrices
W = cell(1, length(module_dims) - 1);
W_no_bias = cell(1, length(module_dims) - 1); % regularization requires this
count = 0;
for i = 1:(length(module_dims) - 1)
    n_elements = (module_dims(i) + 1) * module_dims(i + 1);
    W{i} = reshape(w((count + 1):(count + n_elements)), module_dims(i + 1), module_dims(i) + 1);
    W_no_bias{i} = W{i};
    W_no_bias{i}(:, 1) = 0;
    count = count + n_elements;
end

% get 'primary' activation functions (the ones used everywhere but the last layer)
g = cell(1, length(module_dims) - 1);
dg = cell(1, length(module_dims) - 1);
for i = 1:(length(module_dims) - 1)
    switch options.activation_funs{i}
        case 'logistic'
            g{i} = @fun.logistic;
            dg{i} = @fun.dLogistic;
        case 'tanh'
            g{i} = @fun.tanh;
            dg{i} = @fun.dTanh;
        case 'ReLU'
            g{i} = @fun.ReLU;
            dg{i} = @fun.dReLU;
        case 'linear'
            g{i} = @(x) x;
            dg{i} = @(x) ones(length(x),1);
    end
end

% get output layer activation function
switch options.activation_funs{end}
    case 'logistic'
        h = @fun.logistic;
        dadz = @(z) diag(fun.dLogistic(z));
    case 'softMax'
        h = @(z) exp(z) / sum(exp(z));
        dadz = @(z) (-h(z) * h(z)') .* (1 - eye(length(z))) + (h(z) * (1 - h(z))') .* eye(length(z)); 
    case 'tanh'
        h = @fun.tanh;
        dadz = @(z) diag(fun.dTanh(z));
    case 'ReLU'
        h = @fun.ReLU;
        dadz = @(z) diag(fun.dReLU(z));
    case 'linear'
        h = @(a) a;
        dadz = @(z) eye(length(z));
end

% get loss function
switch options.loss_fun
    case 'MCCE'
        % multi-class cross-entropy
        my_loss = @(a, y) -y' * log(min(max(a, 0.0001), 0.9999)) - (1 - y)' * log(1 - min(max(a, 0.0001), 0.9999));
        dOda = @(a, y) (min(max(a, 0.0001), 0.9999) - y) ./ ...
            (min(max(a, 0.0001), 0.9999) .* (1 - min(max(a, 0.0001), 0.9999)));
    case 'CCE'
        % categorical cross-entropy
        my_loss = @(a, y) -y' * log(min(max(a, 0.0001), 0.9999));
        dOda = @(a, y) -y ./ min(max(a, 0.0001), 0.9999);
    case 'MSE'
        % mean-squared error
        my_loss = @(a, y) 0.5 * (y - a)' * (y - a);
        dOda = @(a, y) a - y;
end
         
% initialize for accumulation 
O = 0;
Delta_W = cell(1, length(W));
for i = 1:length(Delta_W)
    Delta_W{i} = zeros(size(W{i}));
end
z = arrayfun(@(i) zeros(i, 1), module_dims, 'UniformOutput', 0);
a = arrayfun(@(i) zeros(i, 1), module_dims, 'UniformOutput', 0);

% accumulate
for i = 1:size(X,1) % loop through all training examples in batch   
    % forward pass to get output to compute loss and gradient
    z{1} = X(i, :)';
    for i_layer = 1:(length(module_dims) - 1)
        a{i_layer} = g{i_layer}(z{i_layer});
        z{i_layer + 1} = W{i_layer} * [1 ; a{i_layer}];
    end
    a{end} = h(z{end});
    % vectorize correct label
    y_vec = 1.0 * (y(i) == labels);
    % backprop to get the gradient
    delta = dadz(z{end}) * dOda(a{end}, y_vec);
    Delta_W{end} = Delta_W{end} + delta * [1 ; a{end - 1}]'; 
    for i_layer = (length(module_dims) - 1):-1:2
        delta = W{i_layer}' * delta .* [1 ; dg{i_layer}(z{i_layer})];
        Delta_W{i_layer - 1} = Delta_W{i_layer - 1} + delta(2:end) * [1 ; a{i_layer - 1}]';
    end
    % compute loss
    O_i = my_loss(a{end}, y_vec);
    O = O + O_i;
end

% average loss (and add regularization)
O = O / size(X,1) + ...
    options.lambda / (2 * size(X,1)) * sum(cellfun(@(W_i_no_bias) sum(W_i_no_bias .^ 2, 'all'), W_no_bias));

% average gradient (and add regularization) and return as a vector
dOdw = zeros(length(w), 1);
count = 0;
for i = 1:length(Delta_W)
    dOdW_i = Delta_W{i} / size(X,1) + ...
        options.lambda / size(X,1) * W_no_bias{i};
    num_elements = numel(dOdW_i);
    dOdw((count + 1):(count + num_elements)) = dOdW_i(:);
    count = count + num_elements;
end

end
