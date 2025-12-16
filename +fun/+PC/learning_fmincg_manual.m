function [...
    W_final, A_final, ...
    O_over_time, acc_train_over_time, acc_test_over_time, ...
    a_over_time, dOda_over_time, ...
    varargout] = ...
    learning_fmincg_manual(theta, x, f, df, module_dims, X_train, X_test, y_train, y_test, labels, options)

n_modules = length(module_dims);
mask_w = ((1:length(theta))' <= (length(theta) - n_modules ^ 2));
mask_a = ~mask_w;
batch_size = options.batch_size;
n_batches = ceil(size(X_train,1) / batch_size);
max_iter = options.max_num_epochs * n_batches;
a_allowed = options.A_allowed(:);
thresh_train_acc = options.threshold_training_accuracy;
thresh_test_acc = options.threshold_testing_accuracy;
thresh_time = options.threshold_consecutive_epochs;

acc_fun = @(theta_) fun.PC.get_accuracy(theta_, x, f, df, module_dims, X_train, X_test, y_train, y_test, labels, options);

O_over_time = NaN(1, max_iter);
acc_train_over_time = NaN(1, options.max_num_epochs);
acc_test_over_time = NaN(1, options.max_num_epochs);
a_over_time = NaN(sum(mask_a), max_iter);
dOda_over_time = NaN(sum(mask_a), max_iter);

request_additional_timeseries = false;
if (nargout > 7)
    if (nargout ~= 9)
        error('Wrong number of output arguments (must be 7 or 9)');
    end
    request_additional_timeseries = true;
end
if request_additional_timeseries
    w_over_time = NaN(sum(mask_w), max_iter);
    dOdw_over_time = NaN(sum(mask_w), max_iter);
end

failure = false;
theta_final = theta;

for i_epoch = 1:options.max_num_epochs
    
    fprintf('\nEpoch %i | Calculating accuracy ... ', i_epoch);
    
    % shuffle dataset
    shuffle_index = randperm(size(X_train,1));
    X_train = X_train(shuffle_index, :);
    y_train = y_train(shuffle_index);
    
    % calculate accuracy
    [acc_train_over_time(i_epoch), acc_test_over_time(i_epoch)] = acc_fun(theta_final);
    
    fprintf('| %.1f / %.1f ', acc_train_over_time(i_epoch), acc_test_over_time(i_epoch));
    
    options_epoch = options;
    if (i_epoch <= options.warmup_structure_learning)
        options_epoch.fix_A = true;
        options_epoch.lambda_L1 = 0;
        options_epoch.lambda_DAG = 0;
    elseif (i_epoch <= (options.warmup_structure_learning + options.warmup_structure_learning_penalty))
        options_epoch.lambda_L1 = 0;
        options_epoch.lambda_DAG = 0;
    end
    
    dOdtheta_total = 0;
    
    for i_batch = 1:n_batches
        
        fprintf('\nBatch %i/%i | Update ... ', i_batch, n_batches);
        
        % grab a new batch
        batch_index = ((i_batch - 1) * batch_size + 1):min(i_batch * batch_size, size(X_train,1));
        X_batch = X_train(batch_index, :);
        y_batch = y_train(batch_index);
        
        % fmincg update
        func = @(theta_) fun.PC.get_O_and_dOdtheta_batch(theta_, x, f, df, module_dims, X_batch, y_batch, labels, options_epoch);
        [~, ~, ~, theta_over_time, O_over_time_, dOdtheta_over_time] = ...
            fun.fmincg_standard(func, theta_final, optimset('MaxIter', 1));
        if (length(O_over_time_) == 1)
            % update failed --> quit
            failure = true;
            break;
        end
        O = O_over_time_(1);
        dOdtheta = dOdtheta_over_time(:, 1);
        dOdtheta_total = dOdtheta_total + dOdtheta;
        theta_final = theta_over_time(:, 2);
        
        % boundary conditions on a
        theta_final(mask_a) = min(max(theta_final(mask_a), options.minimum_a), 1) .* a_allowed;
        
        % report
        fprintf('| O = %.2e | norm(dOdw) = %.2e | norm(dOda) = %.2e', ...
            O, norm(dOdtheta(mask_w)), norm(dOdtheta(mask_a)));
        index = (i_epoch - 1) * n_batches + i_batch;
        O_over_time(index) = O;
        a_over_time(:, index) = theta_final(mask_a);
        dOda_over_time(:, index) = dOdtheta(mask_a);
        if request_additional_timeseries
            w_over_time(:, index) = theta_final(mask_w);
            dOdw_over_time(:, index) = dOdtheta(mask_w);
        end
        if options.verbose
            disp(' ');
            disp('A:');
            disp(reshape(theta_final(mask_a), n_modules, n_modules));
        end
     
    end % end loop over batches
    
    if failure
        break;
    end
    
    % check for convergence
    if (norm(dOdtheta_total / n_batches) < 1e-6) || ...
            ( ...
            (i_epoch > thresh_time) && ...
            all(acc_train_over_time((i_epoch - (thresh_time - 1)):i_epoch) >= thresh_train_acc) && ...
            all(acc_test_over_time((i_epoch - (thresh_time - 1)):i_epoch) >= thresh_test_acc) ...
            )
        fprintf('\nConverged!\n');
        O_over_time((i_epoch * n_batches + 1):end) = [];
        a_over_time(:, (i_epoch * n_batches + 1):end) = [];
        dOda_over_time(:, (i_epoch * n_batches + 1):end) = [];
        acc_train_over_time((i_epoch + 1):end) = [];
        acc_test_over_time((i_epoch + 1):end) = [];
        if request_additional_timeseries
            w_over_time(:, (i_epoch * n_batches + 1):end) = [];
            dOdw_over_time(:, (i_epoch * n_batches + 1):end) = [];
        end
        break;
    end
    
end % end loop over epochs

W_final = fun.PC.W_vec_2_cell(theta_final(mask_w), module_dims);
A_final = reshape(theta_final(mask_a), n_modules, n_modules);
if request_additional_timeseries
    varargout{1} = w_over_time;
    varargout{2} = dOdw_over_time;
end

end