function W_cell = W_vec_2_cell(W_vec, module_dims)
    count = 1;
    W_cell = cell(length(module_dims), length(module_dims));
    for i = 1:length(module_dims)
        for j = 1:length(module_dims)      
            nel = (module_dims(i) + 1) * module_dims(j);
            W_cell{i, j} = reshape(W_vec(count:(count + nel - 1)), module_dims(i) + 1, module_dims(j));
            count = count + nel;
        end
    end
end