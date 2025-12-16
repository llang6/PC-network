function [acc_train, acc_test] = get_accuracy(w, ...
    module_dims, ...
    labels, ...
    X_train, y_train, ...
    X_test, y_test, ...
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

num_labels = length(labels);

score_train = zeros(num_labels, 1);
score_test = zeros(num_labels, 1);

% compute training accuracy
for i = 1:size(X_train,1)
    z = X_train(i, :)';
    for i_layer = 1:(length(module_dims) - 1)
        a = g{i_layer}(z);
        z = W{i_layer} * [1 ; a];
    end
    a = h(z);
    y_vec = 1.0 * (y_train(i) == labels);
    [~, ind] = max(a);
    if (y_vec(ind) == 1)
        score_train = score_train + y_vec;
    end
end
n_labels_train = arrayfun(@(label) sum(y_train == label), labels);
acc_train = 100 * mean(score_train ./ n_labels_train);

% compute testing accuracy
for i = 1:size(X_test,1)
    z = X_test(i, :)';
    for i_layer = 1:(length(module_dims) - 1)
        a = g{i_layer}(z);
        z = W{i_layer} * [1 ; a];
    end
    a = h(z);
    y_vec = 1.0 * (y_test(i) == labels);
    [~, ind] = max(a);
    if (y_vec(ind) == 1)
        score_test = score_test + y_vec;
    end
end
n_labels_test = arrayfun(@(label) sum(y_test == label), labels);
acc_test = 100 * mean(score_test ./ n_labels_test);

end