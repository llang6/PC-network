
function [x_final, F_final, dFdx_final, varargout] = ...
    inference_custom(x, fixed_modules, W, A, mdl, options)

% fmincg combined with steepest descent

dFdx_tol = 0.001;
step_init = 2;
step_tol = 2 * eps;
t_tol = 1e6;

x_vec = vertcat(x{:});

F_fun = @(x_vec) fun.PC.get_F_and_dFdx(x_vec, fixed_modules, W, A, mdl, options);
    
if (nargout == 3)
    request_timeseries = false;
    [x_vec_final, F_final, dFdx_vec_final] = fun.fmincg_standard(F_fun, x_vec);
    t = 0;
elseif (nargout == 6)
    request_timeseries = true;
    [x_vec_final, F_final, dFdx_vec_final, x_vec_over_time, F_over_time, dFdx_vec_over_time] = ...
        fun.fmincg_standard(F_fun, x_vec);
    t = size(x_vec_over_time,2);
else
    error('wrong number of output arguments (must be 3 or 6)');
end

x_vec = x_vec_final;
F = F_final;
dFdx_vec = dFdx_vec_final;

while any(abs(dFdx_vec) > dFdx_tol)
    t = t + 1;
    % attempt an update
    step = step_init;
    x_vec_new = x_vec - step * dFdx_vec / norm(dFdx_vec);
    [F_new, dFdx_vec_new] = fun.PC.get_F_and_dFdx(x_vec_new, fixed_modules, W, A, mdl, options);
    while (F_new > F) % || (norm(dFdx_new) > norm(dFdx))
        step = step / 2;
        if (step < step_tol)
            fprintf('\nINFERENCE FAILURE!\n');
            return;
        end
        x_vec_new = x_vec - step * dFdx_vec / norm(dFdx_vec);
        [F_new, dFdx_vec_new] = fun.PC.get_F_and_dFdx(x_vec_new, fixed_modules, W, A, mdl, options);
    end
    x_vec = x_vec_new;
    F = F_new;
    dFdx_vec = dFdx_vec_new;
    if request_timeseries
        x_vec_over_time = [x_vec_over_time, x_vec];
        F_over_time = [F_over_time, F];
        dFdx_vec_over_time = [dFdx_vec_over_time, dFdx_vec];
    end
    if (t > t_tol)
        fprintf('\nINFERENCE FAILURE!\n');
        return;
    end
end

x_final = fun.PC.x_vec_2_cell(x_vec, mdl.module_dims);
F_final = F;
dFdx_final = fun.PC.x_vec_2_cell(dFdx_vec, mdl.module_dims);
if request_timeseries
    x_over_time = cell(1, size(x_vec_over_time,2));
    dFdx_over_time = cell(1, size(dFdx_vec_over_time,2));
    for t = 1:length(x_over_time)
        x_over_time{t} = fun.PC.x_vec_2_cell(x_vec_over_time(:, t), mdl.module_dims);
        dFdx_over_time{t} = fun.PC.x_vec_2_cell(dFdx_vec_over_time(:, t), mdl.module_dims);
    end
    varargout{1} = x_over_time;
    varargout{2} = F_over_time;
    varargout{3} = dFdx_over_time;
end

end
