function W_vec = W_cell_2_vec(W_cell, module_dims)
    W_vec = [];
    for i = 1:length(module_dims)
        for j = 1:length(module_dims)
            W_vec = [W_vec ; W_cell{i, j}(:)];
        end
    end
end