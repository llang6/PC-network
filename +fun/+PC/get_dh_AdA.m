function dh_AdA = get_dh_AdA(A, input, output, cutoff)
    N = size(A,1);
    A_cutoff = A .* (A >= cutoff);
    M = expm(A_cutoff) - eye(N);
    % any --> input
    tf_1 = true(N, 1) * ismember(1:N, input); 
    % output --> any
    tf_2 = ismember((1:N)', output) * true(1, N); 
    % self-connections
    tf_3 = (eye(N) == 1);
    % non-input node projects to output but contains no input information (very bad)
    tf_4 = (~ismember((1:N)', input) .* (sum(M(:, output), 2) > 0) .* ~(sum(M(input, :), 1) > 0)') * true(1, N);
    % non-output node contains input information but does not project to output (bad)
    tf_5 = true(N, 1) * (~ismember(1:N, output) .* (sum(M(input, :), 1) > 0) .* ~(sum(M(:, output), 2) > 0)');
    dh_AdA = 2 * A .* (tf_1 | tf_2 | tf_3 | tf_4 | tf_5);
end