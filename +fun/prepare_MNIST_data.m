function data_out = prepare_MNIST_data(data_options)

% unpack options
test_frac = data_options.test_frac;
z_score = data_options.z_score;
image_labels = data_options.image_labels;
n_per_label = data_options.n_per_label;
filter_width = data_options.filter_width;

% load the MNIST dataset
load('MNIST_data.mat', 'X', 'y'); 

% to speed things up, choose a subset of image labels
X_temp = [];
y_temp = [];
for image_label = image_labels
    pool = X((y == image_label), :);
    X_temp = [X_temp ; pool(randperm(size(pool,1), n_per_label), :)];
    y_temp = [y_temp ; image_label * ones(n_per_label, 1)];
end
X = X_temp;
y = y_temp;

% to speed things up more, smooth/filter to reduce the dimensionality of the data (20x20 --> 10x10)
X_original = X;
y_original = y;
s = sqrt(size(X_original,2));
s_new = ceil(s / filter_width);
filter_grid = reshape(X_original(1, :), s, s);
ind = 0;
for i = 1:s_new
    for j = 1:s_new
        ind = ind + 1;
        block_i = (filter_width * (i - 1) + 1):(filter_width * i);
        block_j = (filter_width * (j - 1) + 1):(filter_width * j);
        filter_grid(block_i, block_j) = ind; 
    end
end
filter_grid = filter_grid';
X_temp = NaN(size(X_original,1), s_new ^ 2);
for i_data = 1:size(X_original,1)
    X_temp(i_data, :) = arrayfun(@(ind) mean(X_original(i_data, (filter_grid(:)' == ind))), unique(filter_grid(:))');
end
X = X_temp;

% pre-process
if z_score
    means = mean(X, 1);
    stdevs = sqrt(var(X, 0, 1));
    stdevs(stdevs == 0) = 1;
    X = (X - means) ./ stdevs;
end

% training / testing split
rng(99995); % for repeatability
test_inds = randperm(size(X,1), round(test_frac * size(X,1))); 
train_inds = setdiff(1:size(X,1), test_inds);
X_train = X(train_inds, :);
y_train = y(train_inds);
X_test = X(test_inds, :);
y_test = y(test_inds);
labels = unique(y);

data_out = struct();
data_out.X_train = X_train;
data_out.y_train = y_train;
data_out.X_test = X_test;
data_out.y_test = y_test;
data_out.labels = labels;
data_out.X_original = X_original;
data_out.y_original = y_original;
data_out.train_inds = train_inds;
data_out.test_inds = test_inds;

end
