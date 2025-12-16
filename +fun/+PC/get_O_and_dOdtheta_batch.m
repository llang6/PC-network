function varargout = ...
    get_O_and_dOdtheta_batch(theta, mdl, X_batch, y_batch, labels, options)
    %{
    average the value of the objective function (O) and the gradient of
    the objective w.r.t. the parameters (dOdtheta) over a batch (X_batch,
    y_batch)
    
    [O_batch, dOdtheta_batch] = ... get_O_and_dOdtheta_batch(  )
        is the 'standard' functionality - the returned derivative will already 
        have parameter fixing options and boundary conditions applied
    
    [O_batch, F_batch, h_batch, ...
     dOdtheta_batch, dOdtheta_batch_raw, ...
     dFdtheta_batch, dFdtheta_batch_raw, ...
     dhdtheta_batch, dhdtheta_batch_raw] = ... get_O_and_dOdtheta_batch(  )
        is the 'advanced' functionality - you get additional derivative
        components and can see what the derivative was before applying
        parameter fixing options and boundary conditions
    %}

    request_additional_outputs = false;
    if (nargout == 9)
        request_additional_outputs = true;
        F_batch = 0;
        h_batch = 0;
        dFdtheta_batch_raw = 0;
        dhdtheta_batch_raw = 0;
    elseif (nargout ~= 2)
        error('Wrong number of outputs (must be 2 or 9)');
    end
            
    O_batch = 0;
    dOdtheta_batch_raw = 0;
    for i_data = 1:size(X_batch,1)
        x_data = reshape(X_batch(i_data, :), [], 1);
        y_data = arrayfun(@(i_labels) 1.0 * (y_batch{i_labels}(i_data) == labels{i_labels}), ...
            1:length(labels), 'UniformOutput', 0);
        if request_additional_outputs
            [O, dOdtheta, F, h, dFdtheta, dhdtheta] = ...
                fun.PC.get_O_and_dOdtheta(x_data, y_data, theta, mdl, options);
            F_batch = F_batch + F;
            h_batch = h_batch + h;
            dFdtheta_batch_raw = dFdtheta_batch_raw + dFdtheta;
            dhdtheta_batch_raw = dhdtheta_batch_raw + dhdtheta;
        else
            [O, dOdtheta] = fun.PC.get_O_and_dOdtheta(x_data, y_data, theta, mdl, options);
        end
        O_batch = O_batch + O;
        dOdtheta_batch_raw = dOdtheta_batch_raw + dOdtheta;
    end
    O_batch = O_batch / size(X_batch,1);
    dOdtheta_batch_raw = dOdtheta_batch_raw / size(X_batch,1);
    dOdtheta_batch = fun.PC.handle_conditions(dOdtheta_batch_raw, theta, mdl.module_dims, options);
    
    if request_additional_outputs
        F_batch = F_batch / size(X_batch,1);
        h_batch = h_batch / size(X_batch,1);
        dFdtheta_batch_raw = dFdtheta_batch_raw / size(X_batch,1);
        dFdtheta_batch = fun.PC.handle_conditions(dFdtheta_batch_raw, theta, mdl.module_dims, options);
        dhdtheta_batch_raw = dhdtheta_batch_raw / size(X_batch,1);
        dhdtheta_batch = fun.PC.handle_conditions(dhdtheta_batch_raw, theta, mdl.module_dims, options);
        varargout{1} = O_batch;
        varargout{2} = F_batch;
        varargout{3} = h_batch;
        varargout{4} = dOdtheta_batch;
        varargout{5} = dOdtheta_batch_raw;
        varargout{6} = dFdtheta_batch;
        varargout{7} = dFdtheta_batch_raw;
        varargout{8} = dhdtheta_batch;
        varargout{9} = dhdtheta_batch_raw;
    else
        varargout{1} = O_batch;
        varargout{2} = dOdtheta_batch;
    end
end
