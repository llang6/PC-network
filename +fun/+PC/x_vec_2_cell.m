function x = x_vec_2_cell(x_vec, module_dims)
    cumul_sum = cumsum(module_dims);
    x = cell(1, length(module_dims));
    x{1} = x_vec(1:module_dims(1));
    for i = 2:length(module_dims)
        x{i} = x_vec((cumul_sum(i - 1) + 1):cumul_sum(i));
    end
end