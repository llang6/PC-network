function test_accuracy = minimum_distance_classifier(X_train, y_train, X_test, y_test, labels)

centroids = cell2mat(arrayfun(@(x) mean(X_train(y_train == x, :), 1), labels, 'UniformOutput', 0));
score_vec = zeros(length(labels), 1);
for i_ex = 1:size(X_test,1)
    d = arrayfun(@(i_cent) sqrt(sum((X_test(i_ex, :) - centroids(i_cent, :)) .^ 2)), 1:size(centroids,1));
    [~, ind] = min(d);
    if (y_test(i_ex) == labels(ind))
        score_vec = score_vec + 1.0 * (labels == labels(ind));
    end
end
n_labels_test = arrayfun(@(label) sum(y_test == label), labels);
test_accuracy = 100 * mean(score_vec ./ n_labels_test);

end