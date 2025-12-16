function dQdtheta_modified = handle_conditions(dQdtheta_raw, theta, module_dims, options)
    mask_a = ((1:length(theta))' > (length(theta) - length(module_dims) ^ 2));
    mask_w = ~mask_a;
    
    dQdtheta_modified = dQdtheta_raw;
    
    % parameter-fixing options
    if options.fix_A, dQdtheta_modified(mask_a) = 0; end
    if options.fix_W, dQdtheta_modified(mask_w) = 0; end
    
    % boundary conditions for A
    % added 7/19/24 (I don't *think* it should affect A, just convergence?)
    % if A is at a boundary and the derivative wants to push it even further, null it
    % -------------------------------------------------------------------------------------------------------------
    %
    % a = theta(mask_a);
    % dQda = dQdtheta_modified(mask_a);
    % dQda((a >= 1 & dQda < 0) | (a <= options.minimum_a & dQda > 0)) = 0;
    % dQdtheta_modified(mask_a) = dQda;
    %
    mask = (mask_a & (theta >= 1) & (dQdtheta_modified < 0)) | ...
        (mask_a & (theta <= options.minimum_a) & (dQdtheta_modified > 0));
    dQdtheta_modified(mask) = 0;
    % -------------------------------------------------------------------------------------------------------------
end
