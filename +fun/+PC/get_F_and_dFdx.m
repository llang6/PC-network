function [F, dFdx] = get_F_and_dFdx(x_vec, fixed_modules, W, A, mdl, options)
    module_dims = mdl.module_dims;
    f = mdl.f;
    df = mdl.df;
    
    % reshape x
    x = fun.PC.x_vec_2_cell(x_vec, module_dims);
    % compute mu and e based on x
    mu = cell(1, length(module_dims));
    e = cell(1, length(module_dims));
    for i = 1:length(module_dims)
        mu_i = zeros(module_dims(i), 1);
        for j = 1:length(module_dims)
            f_tilde = [1 ; f(x{j})];
            mu_i = mu_i + A(j, i) * W{j, i}' * f_tilde;
        end
        mu{i} = mu_i;
        e{i} = options.error_weights(i) * (x{i} - mu{i});
    end
    % compute F
    F = 0.5 * sum(vertcat(e{:}) .^ 2);
    % compute gradient of F w.r.t. x
    dFdx_cell = cell(1, length(module_dims)); 
    for i = 1:length(module_dims)
        if ismember(i, fixed_modules)
            dFdx_cell{i} = zeros(module_dims(i), 1);
        else
            temp = 0 * e{i};
            for j = 1:length(module_dims)
                W_tilde = W{i, j}(2:end, :);
                temp = temp + (A(i, j) * W_tilde * e{j} .* df(x{i}));
            end
            dFdx_cell{i} = e{i} - temp;
        end
    end
    dFdx = vertcat(dFdx_cell{:});
end
