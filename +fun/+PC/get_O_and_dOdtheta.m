function [O, dOdtheta, varargout] = get_O_and_dOdtheta(x_data, y_data, theta, mdl, options)
    % calculate the value of the objective function (O) and the gradient of
    % the objective w.r.t. the parameters (dOdtheta) for a single training
    % example (x_data, y_data)
    
    % [O, dOdtheta, F, h, dFdtheta, dhdtheta] = ...
    %   gives you additional components of the objective and derivative
    
    % note that this function no longer applies any boundary conditions to
    % dOdtheta (it is now used for calculating the raw derivative) - conditions 
    % are handled by get_O_and_dOdtheta_batch, so even if the batch size is 1, 
    % use that instead!
    
    % theta = [w ; a]
    % O = F + h_w(w) + h_A(A)
    % dO/dtheta = [dO/dw ; dO/da]
    % dO/dw = dF/dw + dh_w(w)/dw
    % dO/dA = dF/dA + dh_A(A)/dA

    module_dims = mdl.module_dims;
    n_modules = mdl.n_modules;
    f = mdl.f;
    df = mdl.df;
    input = mdl.input_modules;
    output = mdl.output_modules;
    
    mask_w = ((1:length(theta))' <= (length(theta) - n_modules ^ 2));
    mask_a = ~mask_w;
    W = fun.PC.W_vec_2_cell(theta(mask_w), module_dims);
    A = min(max(reshape(theta(mask_a), n_modules, n_modules), options.minimum_a), 1) .* options.A_allowed;

    w_no_bias = NaN(sum(cellfun(@(W_ij) numel(W_ij), W), 'all'), 1);
    count = 0;
    for i = 1:length(module_dims)
        for j = 1:length(module_dims)
            W_ij = W{i, j};
            W_ij(1, :) = zeros(1, module_dims(j));
            w_no_bias((count + 1):(count + numel(W_ij))) = W_ij(:);
            count = count + numel(W_ij);
        end
    end
    
    % re-zero initial values
    x = arrayfun(@(dim) zeros(dim, 1), module_dims, 'UniformOutput', 0);
    for i = 1:n_modules
        x{i} = zeros(module_dims(i), 1);
    end

    % set external vertices
    x{input} = x_data;
    for i = 1:length(output)
        x{end - length(output) + i} = y_data{i};
    end

    % --- INFERENCE (for fixed weights, update x) ---
    fixed_modules = [input, output];
    switch options.optimizer_for_inference_training
        case 'custom'
            [x, F, ~] = fun.PC.inference_custom(x, fixed_modules, W, A, mdl, options);
        case 'fmincg'
            [x, F, ~] = fun.PC.inference_fmincg(x, fixed_modules, W, A, mdl, options);
        case 'custom_old'
            [x, F, ~] = fun.PC.inference_custom_old(x, fixed_modules, W, A, mdl, options);
    end
    
    % fprintf('    F = %.4e\n', F);

    % calculate prediction errors at equilibrium
    mu = cell(1, n_modules);
    e = cell(1, n_modules);
    for i = 1:n_modules
        mu_i = zeros(module_dims(i), 1);
        for j = 1:n_modules
            f_tilde = [1 ; f(x{j})];
            mu_i = mu_i + A(j, i) * W{j, i}' * f_tilde;
        end
        mu{i} = mu_i;
        e{i} = options.error_weights(i) * (x{i} - mu{i});
    end

    % calculate gradient of F w.r.t. w and w.r.t. A
    dFdw = zeros(sum(mask_w), 1);
    dFdA = zeros(n_modules, n_modules);
    count = 1;
    for i = 1:n_modules
        for j = 1:n_modules
            f_tilde = [1 ; f(x{i})];
            % dFdW
            dFdW_ij = -A(i, j) * f_tilde * e{j}';
            dFdw(count:(count + numel(dFdW_ij) - 1)) = dFdW_ij(:);
            count = count + numel(dFdW_ij);
            % dFdA
            dFdA(i, j) = -e{j}' * W{i, j}' * f_tilde;
        end
    end
    
    % calculate O
    h_w = options.lambda / 2 * sum(w_no_bias .^ 2);
    h_A = options.lambda_L1 * sum(abs(A), 'all');        
    h_A = h_A + options.lambda_cyclic * (trace(expm(A .* A)) - n_modules);
    h_A = h_A + options.lambda_acausal * fun.PC.get_h_A(A, input, output, options.cutoff_a);
    O = F + h_w + h_A;
    
    % calculate gradient of O w.r.t. w and w.r.t. A
    dh_wdw = options.lambda * w_no_bias;
    dOdw = dFdw + dh_wdw;
    dh_AdA = options.lambda_L1 * sign(A); 
    dh_AdA = dh_AdA + options.lambda_cyclic * 2 * A .* (expm(A .* A))';
    dh_AdA = dh_AdA + options.lambda_acausal * fun.PC.get_dh_AdA(A, input, output, options.cutoff_a);
    dOdA = dFdA + dh_AdA;
    
    dOdtheta = [dOdw ; dOdA(:)];
    dFdtheta = [dFdw ; dFdA(:)];
    dhdtheta = [dh_wdw ; dh_AdA(:)];
    
    if (nargout > 2)
        if (nargout ~= 6)
            error('Invalid number of requested outputs from get_O_and_dOdtheta. Must be 2 or 6');
        end
        varargout{1} = F;
        varargout{2} = [h_w ; h_A];
        varargout{3} = dFdtheta;
        varargout{4} = dhdtheta;
    end
    
end
