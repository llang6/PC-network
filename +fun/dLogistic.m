function y = dLogistic(x)
    y = fun.logistic(x) .* (1 - fun.logistic(x));
end