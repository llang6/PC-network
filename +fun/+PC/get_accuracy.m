function [acc_train, acc_test] = ...
    get_accuracy(theta, mdl, X_train, X_test, y_train, y_test, labels, options)

    n_modules = mdl.n_modules;
    module_dims = mdl.module_dims;
    
    mask_w = ((1:length(theta))' <= (length(theta) - n_modules ^ 2));
    mask_a = ~mask_w;
    W = fun.PC.W_vec_2_cell(theta(mask_w), module_dims);
    A = reshape(theta(mask_a), n_modules, n_modules);
    
    acc_train_vec = cell(1, length(labels));
    acc_test_vec = cell(1, length(labels));
    n_labels_train = cell(1, length(labels));
    n_labels_test = cell(1, length(labels));
    for i_labels = 1:length(labels)
        acc_train_vec{i_labels} = zeros(length(labels{i_labels}), 1);
        acc_test_vec{i_labels} = zeros(length(labels{i_labels}), 1);
        n_labels_train{i_labels} = arrayfun(@(label) sum(y_train{i_labels} == label), labels{i_labels});
        n_labels_test{i_labels} = arrayfun(@(label) sum(y_test{i_labels} == label), labels{i_labels});
    end
    
    fixed_modules = 1;
    x = arrayfun(@(dim) zeros(dim, 1), module_dims, 'UniformOutput', 0);
    
    % training accuracy
    for i_data = 1:size(X_train,1)
        % re-zero initial values
        for i = 1:length(module_dims)
            x{i} = zeros(module_dims(i), 1);
        end
        % set external vertices
        x{1} = reshape(X_train(i_data, :), [], 1);
        % INFERENCE
        switch options.optimizer_for_inference_prediction
            case 'custom'
                [x, ~, ~] = fun.PC.inference_custom(x, fixed_modules, W, A, mdl, options);
            case 'fmincg'
                [x, ~, ~] = fun.PC.inference_fmincg(x, fixed_modules, W, A, mdl, options);
            case 'custom_old'
                [x, ~, ~] = fun.PC.inference_custom_old(x, fixed_modules, W, A, mdl, options);
        end
        % label predictions
        for i_labels = 1:length(labels)
            [~, ind] = max(x{end - length(labels) + i_labels});
            if (labels{i_labels}(ind) == y_train{i_labels}(i_data))
                acc_train_vec{i_labels} = acc_train_vec{i_labels} + ...
                    1.0 * (labels{i_labels} == y_train{i_labels}(i_data));
            end
        end
    end
    acc_train = arrayfun(@(i_labels) 100 * mean(acc_train_vec{i_labels} ./ n_labels_train{i_labels}), ...
        (1:length(labels))');
    
    % testing accuracy
    for i_data = 1:size(X_test,1)
        % re-zero initial values
        for i = 1:length(module_dims)
            x{i} = zeros(module_dims(i), 1);
        end
        % set external vertices
        x{1} = reshape(X_test(i_data, :), [], 1);
        % INFERENCE
        switch options.optimizer_for_inference_prediction
            case 'custom'
                [x, ~, ~] = fun.PC.inference_custom(x, fixed_modules, W, A, mdl, options);
            case 'fmincg'
                [x, ~, ~] = fun.PC.inference_fmincg(x, fixed_modules, W, A, mdl, options);
            case 'custom_old'
                [x, ~, ~] = fun.PC.inference_custom_old(x, fixed_modules, W, A, mdl, options);
        end
        % label predictions
        for i_labels = 1:length(labels)
            [~, ind] = max(x{end - length(labels) + i_labels});
            if (labels{i_labels}(ind) == y_test{i_labels}(i_data))
                acc_test_vec{i_labels} = acc_test_vec{i_labels} + ...
                    1.0 * (labels{i_labels} == y_test{i_labels}(i_data));
            end
        end
    end
    acc_test = arrayfun(@(i_labels) 100 * mean(acc_test_vec{i_labels} ./ n_labels_test{i_labels}), ...
        (1:length(labels))');

end
