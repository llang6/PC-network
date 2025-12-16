function [x_final, F_final, dFdx_final, varargout] = ...
    inference_custom_old(x, fixed_modules, W, A, f, df, module_dims, options)
% this function is broken but unused --- fix it later

x_vec = vertcat(x{:});

traceOfX = {};
traceOfF = [];
traceOfNormDFdx = [];

% steepest descent

% maxIter = 100000;
% tolGrad = 1e-6;
% initStep = 2;
% tolStep = 1e-64;

% for i = 1:maxIter
%     % current values
%     %fprintf('\n    step %i | ', i);
%     [F, dFdx] = getFAndDFdx(x_vec, fixedModules, W, A, f, df, module_dims, options);
%     %fprintf('F = %.1e | norm(dFdx) = %.1e | ', F, norm(dFdx));
%     traceOfX{i} = xVec2Cell(x_vec, module_dims);
%     traceOfF(i) = F;
%     traceOfNormDFdx(i) = norm(dFdx);
%     if (norm(dFdx) < tolGrad)
%         %fprintf('converged (success)\n');
%         break;
%     end
%     % attempt an update
%     step = initStep;
%     x_vec_new = x_vec - step * dFdx / norm(dFdx);
%     [F_new, dFdx_new] = getFAndDFdx(x_vec_new, fixedModules, W, A, f, df, module_dims, options);
%     while (F_new > F) % || (norm(dFdx_new) > norm(dFdx))
%         step = step / 2;
%         if (step < tolStep)
%             break;
%         end
%         x_vec_new = x_vec - step * dFdx / norm(dFdx);
%         [F_new, dFdx_new] = getFAndDFdx(x_vec_new, fixedModules, W, A, f, df, module_dims, options);
%     end
%     x_vec = x_vec_new;
%     if (step < tolStep)
%         fprintf('\nINFERENCE FAILURE\n');
%         %fprintf('step_size = %.1e (failure)', step);
%         break;
%     else
%         %fprintf('step_size = %.1e', step);
%     end
% end
% if (i == maxIter)
%     fprintf('\nINFERENCE FAILURE\n');
% end

% new approach -- just run inference for 10 iterations with slowish learning rate?

T = 10;
eta = 0.001;

for i = 1:T
    % current values
    [F, dFdx] = fun.PC.get_F_and_dFdx(x_vec, fixed_modules, W, A, f, df, module_dims, options);
    traceOfX{i} = fun.PC.x_vec_2_cell(x_vec, module_dims);
    traceOfF(i) = F;
    traceOfNormDFdx(i) = norm(dFdx);
    % update
    x_vec = x_vec - eta * dFdx;
end

end