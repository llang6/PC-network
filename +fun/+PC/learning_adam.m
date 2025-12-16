function [...
    W_final, A_final, O_over_time, acc_train_over_time, acc_test_over_time, ...
    a_over_time, dOda_over_time, ...
    varargout] = ...
    learning_adam(theta, mdl, X_train, X_test, y_train, y_test, labels, options)

%{
    Adam learning for PC network
%}

n_modules = mdl.n_modules;
module_dims = mdl.module_dims;

mask_w = ((1:length(theta))' <= (length(theta) - n_modules ^ 2));
mask_a = ~mask_w;

alpha_w = options.adam_alpha_w;
alpha_a = options.adam_alpha_a;
beta1 = options.adam_beta1;
beta2 = options.adam_beta2;
epsilon = options.adam_epsilon;
reset_time = options.adam_reset_time;
a_allowed = options.A_allowed(:);
thresh_train_acc = options.threshold_training_accuracy;
thresh_test_acc = options.threshold_testing_accuracy;
thresh_time = options.threshold_consecutive_epochs;
batch_size = options.batch_size;
n_batches = ceil(size(X_train,1) / batch_size);
max_iter = options.max_num_epochs * n_batches;

acc_fun = @(theta_) fun.PC.get_accuracy(theta_, mdl, X_train, X_test, y_train, y_test, labels, options);

O_over_time = NaN(1, max_iter);
acc_train_over_time = NaN(length(labels), options.max_num_epochs);
acc_test_over_time = NaN(length(labels), options.max_num_epochs);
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

theta_final = theta;
m_w = 0;
v_w = 0;
t_w = 0;
m_a = 0;
v_a = 0;
t_a = 0;

for i_epoch = 1:options.max_num_epochs
    
    if (i_epoch > 1) && options.plot_structure_learning_progress
        fig = figure(5); clf; sgtitle('Structure learning');
        fig.Position = [542, 252, 965, 825];
        count = 0;
        for i = 1:length(module_dims)
            for j = 1:length(module_dims)
                count = count + 1;
                ind = sub2ind([length(module_dims), length(module_dims)], i, j);
                subplot(length(module_dims), length(module_dims), count);
                plot(a_over_time(ind, :), 'linewidth', 2);
                ylim([0, 1]);
                %xlim([1, size(a_over_time,2)]);
                title(sprintf('a^{(%i \\rightarrow %i)}', i, j));
                set(gca, 'tickdir', 'out', 'color', 'none', 'box', 'off');
            end
        end
        drawnow;
    end
    
    fprintf('\nEpoch %i | Calculating accuracy ... ', i_epoch);
    
    % shuffle dataset
    shuffle_index = randperm(size(X_train,1));
    X_train = X_train(shuffle_index, :);
    y_train = cellfun(@(y_train_i) y_train_i(shuffle_index), y_train, 'UniformOutput', 0);
    
    % calculate accuracy
    [acc_train_over_time(:, i_epoch), acc_test_over_time(:, i_epoch)] = acc_fun(theta_final);
    
    for i_labels = 1:length(labels)
        fprintf('| %.1f / %.1f ', acc_train_over_time(i_labels, i_epoch), acc_test_over_time(i_labels, i_epoch));
    end
    
    dOdtheta_total = 0; % accumulate over batches to check for convergence
    
    for i_batch = 1:n_batches
        
        fprintf('\n    Batch %i/%i | Update ... ', i_batch, n_batches);
        
        % grab a new batch
        batch_index = ((i_batch - 1) * batch_size + 1):min(i_batch * batch_size, size(X_train,1));
        X_batch = X_train(batch_index, :);
        y_batch = cellfun(@(y_train_i) y_train_i(batch_index), y_train, 'UniformOutput', 0);
        
        % calculate objective and gradient
        [O, F, h, ...
            dOdtheta, dOdtheta_raw, ...
            dFdtheta, dFdtheta_raw, ...
            dhdtheta, dhdtheta_raw] = ...
            fun.PC.get_O_and_dOdtheta_batch(theta_final, mdl, X_batch, y_batch, labels, options);
        if (i_epoch <= options.warmup_structure_learning)
            O = F + h(1);
            dOdtheta(mask_a) = 0;
            dFdtheta(mask_a) = 0;
            dhdtheta(mask_a) = 0;
            t_a = 0;
        elseif (i_epoch <= (options.warmup_structure_learning + options.warmup_structure_learning_penalty))
            O = F + h(1);
            dhdtheta(mask_a) = 0;
            dOdtheta(mask_a) = dFdtheta(mask_a);
            if (i_epoch == (options.warmup_structure_learning + 1))
                t_a = 0;
            end
        end
        dOdtheta_total = dOdtheta_total + dOdtheta * batch_size;
        
        % report
        fprintf('| O = %.2e | F = %.2e | norm(dOdw) = %.2e | norm(dOda) = %.2e', ...
            O, F, norm(dOdtheta(mask_w)), norm(dOdtheta(mask_a)));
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
            disp(reshape(theta_final(mask_a), length(module_dims), length(module_dims)));
            disp('dO/dA:');
            disp(reshape(dOdtheta(mask_a), length(module_dims), length(module_dims)));
            disp('dO/dA (raw):');
            disp(reshape(dOdtheta_raw(mask_a), length(module_dims), length(module_dims)));
            disp('dF/dA (raw):');
            disp(reshape(dFdtheta_raw(mask_a), length(module_dims), length(module_dims)));
            disp('dh_A/dA (raw):');
            disp(reshape(dhdtheta_raw(mask_a), length(module_dims), length(module_dims)));
        end
                
        % adam update: w
        t_w = t_w + 1;
        m_w = beta1 * m_w + (1 - beta1) * dOdtheta(mask_w);
        v_w = beta2 * v_w + (1 - beta2) * dOdtheta(mask_w) .^ 2;
        m_hat_w = m_w / (1 - beta1 ^ t_w);
        v_hat_w = v_w / (1 - beta2 ^ t_w);
        w_final = theta_final(mask_w) - alpha_w * m_hat_w ./ (sqrt(v_hat_w) + epsilon);
        
        % adam update: a
        t_a = t_a + 1;
        m_a = beta1 * m_a + (1 - beta1) * dOdtheta(mask_a);
        v_a = beta2 * v_a + (1 - beta2) * dOdtheta(mask_a) .^ 2;
        m_hat_a = m_a / (1 - beta1 ^ t_a);
        v_hat_a = v_a / (1 - beta2 ^ t_a);
        a_final = theta_final(mask_a) - alpha_a * m_hat_a ./ (sqrt(v_hat_a) + epsilon);
        
        % boundary conditions on a
        a_final = min(max(a_final, options.minimum_a), 1) .* a_allowed;
        
        theta_final = [w_final ; a_final];
            
        % reset?
        if (t_w == reset_time)
            m_w = 0;
            v_w = 0;
            t_w = 0;
        end
        if (t_a == reset_time)
            m_a = 0;
            v_a = 0;
            t_a = 0;
        end
        
    end % end loop over batches
    
    if (norm(dOdtheta_total / size(X_train,1)) < 1e-6) || ...
            ( ...
            (i_epoch > thresh_time) && ...
            all(all(acc_train_over_time(:, (i_epoch - (thresh_time - 1)):i_epoch) >= thresh_train_acc)) && ...
            all(all(acc_test_over_time(:, (i_epoch - (thresh_time - 1)):i_epoch) >= thresh_test_acc)) ...
            )
        fprintf('\nConverged!\n');
        O_over_time((i_epoch * n_batches + 1):end) = [];
        a_over_time(:, (i_epoch * n_batches + 1):end) = [];
        dOda_over_time(:, (i_epoch * n_batches + 1):end) = [];
        acc_train_over_time(:, (i_epoch + 1):end) = [];
        acc_test_over_time(:, (i_epoch + 1):end) = [];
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