function [x_final, F_final, dFdx_final, varargout] = ...
    inference_fmincg(x, fixed_modules, W, A, mdl, options)

x_vec = vertcat(x{:});

F_fun = @(x_vec) fun.PC.get_F_and_dFdx(x_vec, fixed_modules, W, A, mdl, options);
    
if (nargout == 3)
    [x_vec_final, F_final, dFdx_vec_final] = fun.fmincg_standard(F_fun, x_vec);
elseif (narargout == 6)
    [x_vec_final, F_final, dFdx_vec_final, x_vec_over_time, F_over_time, dFdx_vec_over_time] = ...
        fun.fmincg_standard(F_fun, x_vec);
    x_over_time = cell(1, size(x_vec_over_time,2));
    dFdx_over_time = cell(1, size(dFdx_vec_over_time,2));
    for t = 1:size(x_vec_over_time,2)
        x_over_time{t} = fun.PC.x_vec_2_cell(x_vec_over_time(:, t), mdl.module_dims);
        dFdx_over_time{t} = fun.PC.x_vec_2_cell(dFdx_vec_over_time(:, t), mdl.module_dims);
    end
    varargout{1} = x_over_time;
    varargout{2} = F_over_time;
    varargout{3} = dFdx_over_time;
else
    error('wrong number of output arguments (must be 3 or 6)');
end
x_final = fun.PC.x_vec_2_cell(x_vec_final, mdl.module_dims);
dFdx_final = fun.PC.x_vec_2_cell(dFdx_vec_final, mdl.module_dims);

end
