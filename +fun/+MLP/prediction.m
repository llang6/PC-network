function a = prediction(w, ...
    module_dims, ...
    x, ...
    options)

% reshape parameter vector into matrices
W = cell(1, length(module_dims) - 1);
count = 0;
for i = 1:(length(module_dims) - 1)
    n_elements = (module_dims(i) + 1) * module_dims(i + 1);
    W{i} = reshape(w((count + 1):(count + n_elements)), module_dims(i + 1), module_dims(i) + 1);
    count = count + n_elements;
end

% get 'primary' activation functions (the ones used everywhere but the last layer)
g = cell(1, length(module_dims) - 1);
for i = 1:(length(module_dims) - 1)
    switch options.activation_funs{i}
        case 'logistic'
            g{i} = @fun.logistic;
        case 'tanh'
            g{i} = @fun.tanh;
        case 'ReLU'
            g{i} = @fun.ReLU;
        case 'linear'
            g{i} = @(x) x;
    end
end

% get output layer activation function
switch options.activation_funs{end}
    case 'logistic'
        h = @fun.logistic;
    case 'softMax'
        h = @(z) exp(z) / sum(exp(z));
    case 'tanh'
        h = @fun.tanh;
    case 'ReLU'
        h = @fun.ReLU;
    case 'linear'
        h = @(a) a;
end

% forward pass
z = arrayfun(@(i) zeros(i, 1), module_dims, 'UniformOutput', 0);
a = arrayfun(@(i) zeros(i, 1), module_dims, 'UniformOutput', 0);

z{1} = x;
for i_layer = 1:(length(module_dims) - 1)
    a{i_layer} = g{i_layer}(z{i_layer});
    z{i_layer + 1} = W{i_layer} * [1 ; a{i_layer}];
end
a{end} = h(z{end});

end