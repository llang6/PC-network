function [...
    w, ...
    O_over_time, acc_train_over_time, acc_test_over_time, ...
    varargout] = ...
    learning_adam(w_init, module_dims, X_train, X_test, y_train, y_test, labels, options)
%{
    Adam optimizer for MLP learning
%}
            
% unpack options
alpha = options.adam_alpha;
beta1 = options.adam_beta1;
beta2 = options.adam_beta2;
epsilon = options.adam_epsilon;
reset_time = options.adam_reset_time;
max_num_epochs = options.max_num_epochs;
batch_size = options.batch_size;
n_batches = ceil(size(X_train,1) / batch_size); % number of batches per epoch
max_iter = max_num_epochs * n_batches;
thresh_acc_train = options.threshold_training_accuracy;
thresh_acc_test = options.threshold_testing_accuracy;
thresh_time = options.threshold_consecutive_epochs;

% initialize
m = 0;
v = 0;
t = 0;
w = w_init;
acc_train_over_time = NaN(1, max_num_epochs);
acc_test_over_time = NaN(1, max_num_epochs);
O_over_time = NaN(1, max_num_epochs);

% learning
for i_epoch = 1:max_num_epochs

    fprintf('\nEpoch %i | Acc ... ', i_epoch);

    % shuffle dataset
    shuffle_index = randperm(size(X_train,1));
    X_train_shuffle = X_train(shuffle_index, :);
    y_train_shuffle = y_train(shuffle_index);

    % calculate accuracy
    [acc_train_over_time(i_epoch), acc_test_over_time(i_epoch)] = fun.MLP.get_accuracy(w, ...
            module_dims, ...
            labels, ...
            X_train, y_train, ...
            X_test, y_test, ...
            options);

    fprintf('| %.1f / %.1f | Update ... ', acc_train_over_time(i_epoch), acc_test_over_time(i_epoch));

    O_total = 0;
    dOdw_total = 0;

    for i_batch = 1:ceil(size(X_train,1) / batch_size)

        % grab a new batch
        batch_index = ((i_batch - 1) * batch_size + 1):min(i_batch * batch_size, size(X_train,1));
        X_batch = X_train_shuffle(batch_index, :);
        y_batch = y_train_shuffle(batch_index);

        % calculate loss and gradient
        [cost, grad] = fun.MLP.get_O_and_dOdw(w, ...
            module_dims, ...
            labels, ...
            X_batch, y_batch, ...
            options);
        O_total = O_total + cost * size(X_batch,1);
        dOdw_total = dOdw_total + grad * size(X_batch,1);

        % adam update
        t = t + 1;
        m = beta1 * m + (1 - beta1) * grad;
        v = beta2 * v + (1 - beta2) * grad .^ 2;
        m_hat = m / (1 - beta1 ^ t);
        v_hat = v / (1 - beta2 ^ t);
        w = w - alpha * m_hat ./ (sqrt(v_hat) + epsilon);
        if (t == reset_time)
            m = 0;
            v = 0;
            t = 0;
        end

    end % end loop over batches

    O_mean = O_total / size(X_train,1);
    fprintf('| Mean objective = %.1e', O_mean);
    O_over_time(i_epoch) = O_mean;
    grad_mean = dOdw_total / size(X_train,1);

    if (norm(grad_mean) < 1e-6) || ...
        ( ...
        (i_epoch > thresh_time) && ...
        all(acc_train_over_time((i_epoch - (thresh_time - 1)):i_epoch) >= thresh_acc_train) && ...
        all(acc_test_over_time((i_epoch - (thresh_time - 1)):i_epoch) >= thresh_acc_test) ...
        )
        fprintf('\nConverged!\n');
        O_over_time((i_epoch + 1):end) = [];
        acc_train_over_time((i_epoch + 1):end) = [];
        acc_test_over_time((i_epoch + 1):end) = [];
        break;
    end

end % end loop over epochs

fprintf('\nFinal objective = %.4e\n', O_over_time(end));

end