#include <algorithm>
#include <cstdio>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>
#include <cmath>
#include <random>
#include "cli_helpers.hpp"
#include "mnist.hpp"

using namespace std;

typedef vector<double> vec;
typedef vector<vec> matrix;

struct Network {
    int numLayers;
    vector<int> sizes; // number of neurons in each layer
    vector<matrix> weightsMatrices; // the weights of each neuron in each layer.

    vector<vec> b; // biases of each neuron, for each layer
};

struct SavedValues {
    vector<vec> z; // the preactivations (aka "weighted sums") of the neurons in each layer.
    vector<vec> a; // the activations of the neurons in each layer.
};

struct Gradient {
    vector<matrix> wAdjoint; // dc/dw for each weight for each neuron in each layer
    vector<vec> bAdjoint; // dc/db for each bias for each neuron in each layer
};

struct EvalResult {
    double loss;
    double accuracy;
};

/*
 * The sigmoid squashes any preactivation z into a number strictly between 0 and 1, so every
 * neuron's activation (except for the input layer, whose activations are just the pixels) is
 * always between 0 and 1. The output layer's activations then get compared against the one-hot
 * y in the quadratic cost, 0.5 * sum of (a_j - y_j)^2, to get the cost of a specific example.
 */
double sigmoid(double z) {
    return 1.0 / (1.0 + exp(-z));
}

double sigmoidPrime(double z) {
    double s = sigmoid(z);
    return s * (1.0 - s);
}


// this function copies the examples from start up to (but not including) end into a new dataset.
Dataset dataset_splitting(const Dataset& full_dataset, int start, int end) {
    if (start < 0 || start > end || end > static_cast<int>(full_dataset.size())) {
        throw out_of_range("dataset_splitting: invalid range [" + to_string(start) + ", " + to_string(end) + ")");
    }

    Dataset new_dataset;
    new_dataset.rows = full_dataset.rows;
    new_dataset.cols = full_dataset.cols;
    new_dataset.images.reserve(end - start);
    new_dataset.labels.reserve(end - start);

    for (int i = start; i < end; i++) {
        new_dataset.images.push_back(full_dataset.images[i]); // copies all of the image's pixels
        new_dataset.labels.push_back(full_dataset.labels[i]);
    }

    return new_dataset;
}

/*
 * Note: the activations of the first layer (layer 0) are verbatim just the "inputLayer" that
 * gets passed in (aka the 28x28 pixels of the image). Layer 0 has no preactivations, because it has
 * no incoming weights or biases.
 */
void forwardPass(vec& inputLayer, Network& net, SavedValues& saved) {
    int layerCount = net.numLayers;

    saved.z = vector<vec>(layerCount);
    saved.a = vector<vec>(layerCount);
    saved.a[0] = inputLayer;

    // we're starting from l = 1, because the input layer activations are already computed
    for (int l = 1; l < layerCount; l++) {
        /*
         * Goal: for each layer (each iteration of this loop) we want to compute all of
         * the activations and preactivations of the neurons of this layer, and then
         * save them to the savedValues for future use.
         */
        matrix& currLayerWeights = net.weightsMatrices[l];
        vec& currLayerBiases = net.b[l];
        int numNeurons = net.sizes[l];

        saved.z[l] = vec(numNeurons);
        saved.a[l] = vec(numNeurons);


        vec& previousLayerActivations = saved.a[l - 1];

        for (int i = 0; i < numNeurons; i++) {
            double sum = 0;
            for (int j = 0; j < net.sizes[l - 1]; j++) {
                sum += currLayerWeights[i][j] * previousLayerActivations[j];
            }

            sum += currLayerBiases[i];

            saved.z[l][i] = sum;
            saved.a[l][i] = sigmoid(sum);
        }
    }
}

void backwardPass(Network& net, SavedValues& saved, Gradient& gradients, vec& y) {
    int layers = net.numLayers;
    /*
     * We store the "zBar" outside the main loop, because the the values of the
     * z adjoints are used between layers - not just within one singular layer.
     */
    vector<vec> zBar(layers);

    for (int i = layers - 1; i > 0; i--) { // loop over layers, from output layer to input layer
        /*
         * size the current layer's zBar vector
         * each neuron has its own associated z Adjoint
         */
        zBar[i] = vec(net.sizes[i]);
        vec aBar(net.sizes[i]);
        if (i == layers - 1) { // check if we are on the output layer.
            /*
             * Compute the a adjoints for the neurons in the output layer.
             * This loops every neuron in the output layer.
            */
            for (int j = 0; j < net.sizes[i]; j++) {
                aBar[j] = saved.a[i][j] - y[j];
            }
        } else {
            // loop over every neuron in the current layer, and calculate its a Adjoint
            for (int j = 0; j < net.sizes[i]; j++) {
                aBar[j] = 0;
                /* Loop over every neuron from the next layer, and use its z adjoints
                 * along with the stored weight that the l+1 neuron has for its connection
                 * with the current neuron.
                */
                for (int k = 0; k < net.sizes[i + 1]; k++) {
                    aBar[j] += zBar[i + 1][k] * net.weightsMatrices[i + 1][k][j];
                }
            }
        }

        /*
         * this loop computes and stores the z adjoint for each neuron in the current layer,
         * (including the output layer), and then computes the w and b adjoints and
         * saves them into the passed-in gradient struct.
         */
        for (int j = 0; j < net.sizes[i]; j++) {
            zBar[i][j] = aBar[j] * sigmoidPrime(saved.z[i][j]);
            gradients.bAdjoint[i][j] = zBar[i][j];

            /* Computes the w Adjoints. Requires looping over every activation from the
             * previous layer (which are "stored values" computed from the forward pass).
             * This is because each neuron has "k" associated w Adjoints, where k is the
             * number of neurons from the layer before it.
             */
            for (int k = 0; k < net.sizes[i - 1]; k++) {
                gradients.wAdjoint[i][j][k] = zBar[i][j] * saved.a[i - 1][k];
            }
        }
    }
}

/*
 * Builds the one-hot output vector for an example: all 0s, except for a 1 at the example's label.
 * It has one entry for each neuron in the output layer, so it works for any number of classes
 * (10 for MNIST, 47 for EMNIST Balanced).
 */
vec build_y(const Dataset& dataset, int example_index, const Network& net) {

    vec y(net.sizes.back(), 0);
    y[dataset.labels[example_index]] = 1;

    return y;

}

EvalResult evaluate(Network& network, Dataset& dataset, SavedValues& savedValues) {
    EvalResult result;

    int num_right = 0;
    double total_cost = 0; // the sum of every example's cost. Gets averaged at the end.

    // loop over every image in the dataset.
    for (int i = 0; i < dataset.size(); i++) {
        forwardPass(dataset.images[i], network, savedValues);

        const vec& outputLayer = savedValues.a[network.numLayers - 1];
        vec y = build_y(dataset, i, network);

        double prediction_value = -1; // every sigmoid output is above 0, so any output beats this
        int prediction_index = 0;

        /*
         * This loop does two things for each output neuron: it checks whether the neuron has the
         * highest activation so far (aka argmax), and it adds the neuron's part of this example's
         * cost onto total_cost. Once the loop finishes, the whole cost of example i has been added.
         */
        for (int j = 0; j < outputLayer.size(); j++) {
            if (outputLayer[j] > prediction_value) {
                prediction_value = outputLayer[j];
                prediction_index = j;
            }

            double diff = outputLayer[j] - y[j];
            total_cost += 0.5 * diff * diff;
        }

        if (prediction_index == dataset.labels[i]) {
            num_right += 1;
        }
    }

    // cast to double, so that we don't do integer division.
    result.loss = total_cost / static_cast<double>(dataset.size());
    result.accuracy = static_cast<double>(num_right) / static_cast<double>(dataset.size());

    return result;
}

// fills the network with random weights and biases. Assumes numLayers and sizes are already set.
void init_network(Network& net, mt19937& rng) {
    net.weightsMatrices = vector<matrix>(net.numLayers);
    net.b = vector<vec>(net.numLayers);

    // we're starting from l = 1, because the input layer has no weights or biases
    for (int l = 1; l < net.numLayers; l++) {
        /*
         * The more neurons the previous layer has, the smaller we make the weights. This
         * keeps the preactivations small, so that the sigmoids don't start out saturated.
         */
        normal_distribution<double> weightDist(0.0, 1.0 / sqrt(net.sizes[l - 1]));
        normal_distribution<double> biasDist(0.0, 1.0);

        net.weightsMatrices[l] = matrix(net.sizes[l], vec(net.sizes[l - 1]));
        net.b[l] = vec(net.sizes[l]);

        for (int i = 0; i < net.sizes[l]; i++) {
            for (int j = 0; j < net.sizes[l - 1]; j++) {
                net.weightsMatrices[l][i][j] = weightDist(rng);
            }
            net.b[l][i] = biasDist(rng);
        }
    }
}

/*
 * Adds the example's gradient into the batch's running total. Both structs have the same
 * shape, so we just add every w adjoint and b adjoint to its matching spot.
 */
void update_gradient(Gradient& batch_gradient, const Gradient& perExample_gradient, const Network& net) {
    // we're starting from l = 1, because the input layer has no weights or biases
    for (int l = 1; l < net.numLayers; l++) {
        for (int i = 0; i < net.sizes[l]; i++) {
            for (int j = 0; j < net.sizes[l - 1]; j++) {
                batch_gradient.wAdjoint[l][i][j] += perExample_gradient.wAdjoint[l][i][j];
            }
            batch_gradient.bAdjoint[l][i] += perExample_gradient.bAdjoint[l][i];
        }
    }
}

void gradientDescent(Network& network, Dataset& full_dataset, mt19937& rng, int batch_size, double learningRate) {
    /*
     * Split the full dataset into 90% training and 10% validation. We use the end of the
     * dataset for validation, which is fine because the EMNIST files are already shuffled, so
     * every class shows up in both sets. For EMNIST Balanced, that's 101,520 training examples
     * and 11,280 validation examples.
     */
    int validation_size = full_dataset.size() / 10;
    int training_size = full_dataset.size() - validation_size;

    Dataset training_set = dataset_splitting(full_dataset, 0, training_size);
    Dataset validation_set = dataset_splitting(full_dataset, training_size, full_dataset.size());

    SavedValues savedValues;

    vector<int> order(training_set.size());
    iota(order.begin(), order.end(), 0); // fills "order" with 0, 1, 2,...,n

    /*
     * Early stopping: we keep track of the lowest validation loss we've seen so far, and a copy
     * of the network from that epoch. We start the best loss off huge, so that the first epoch
     * always counts as an improvement. If the validation loss doesn't beat the best one for
     * "patience" epochs in a row, we stop training and go back to the best network.
     */
    double best_validation_loss = 1e9;
    Network best_network = network;
    int epochs_without_improvement = 0;
    const int patience = 5;

    int epoch = 0;
    /*
     * We assume we are being fed in a randomly initialized NN.
     * At the start of each epoch, shuffle the training set.
     * If batch_size doesn't divide the training set size, the few leftover examples
     * just get skipped that epoch (they get shuffled into a batch in later epochs).
     */

    int num_batches = training_set.size() / batch_size;

    /*
     * Give batch_gradient the same shape as the network's weights and biases, filled with 0s.
     * Layer 0 stays empty, because the input layer has no weights or biases.
     */
    Gradient batch_gradient;
    batch_gradient.wAdjoint.resize(network.numLayers);
    batch_gradient.bAdjoint.resize(network.numLayers);

    for (int l = 1; l < network.numLayers; l++) {
        /*
         * Each neuron in the current layer has its own row of w adjoints, with one w adjoint
         * for each neuron from the layer before it (aka one for each of its weights).
         * This is why the matrix is sizes[l] by sizes[l - 1]. Each neuron only has
         * one bias though, so we only need one b adjoint for each neuron in the layer.
         */
        batch_gradient.wAdjoint[l] = matrix(network.sizes[l], vec(network.sizes[l - 1]));
        batch_gradient.bAdjoint[l] = vec(network.sizes[l]);
    }

    // same shape, also filled with 0s. Will be overwritten by each example, obviously.
    Gradient perExample_gradient = batch_gradient;

    // stays all 0s. Used to reset batch_gradient at the start of each batch.
    const Gradient zero_gradient = batch_gradient;

    while (epoch < 10000) {
        // shuffle the training set at the start of each epoch
        shuffle(order.begin(), order.end(), rng);

        /*
         * now loop over each batch, and calculate the average gradient over that
         * batch, and then step.
        */
        for (int i = 0; i < num_batches; i++) {
            batch_gradient = zero_gradient; // clear out the previous batch's gradients

            // now loop over each one of the "examples" in the current batch.
            for (int j = batch_size * i; j < batch_size * (i + 1); j++) {
                // build the one-hot output vector, y.
                vec y = build_y(training_set, order[j], network);
                forwardPass(training_set.images[order[j]], network, savedValues);
                backwardPass(network, savedValues, perExample_gradient, y);

                // add this example's gradient into the batch's running total.
                update_gradient(batch_gradient, perExample_gradient, network);
            }

            /*
             * Now step every weight and bias in the opposite direction of its gradient.
             * batch_gradient holds the SUM of the gradients over the batch, so dividing by
             * batch_size turns it into the average. We use l, n, and k here because i and j
             * are already taken by the batch and example loops.
             */
            double stepSize = learningRate / batch_size;

            /*
             * Just as usual, the input layer (l=0) doesn't have weights and biases to
             * adjust - so we start from the second layer (l=1).
             */
            for (int l = 1; l < network.numLayers; l++) {
                // loop over each neuron
                for (int n = 0; n < network.sizes[l]; n++) {
                    // loop over the neuron's associated weights
                    for (int k = 0; k < network.sizes[l - 1]; k++) {
                        network.weightsMatrices[l][n][k] -= stepSize * batch_gradient.wAdjoint[l][n][k];
                    }
                    network.b[l][n] -= stepSize * batch_gradient.bAdjoint[l][n];
                }
            }
        }

        /*
         * Now run the network on the validation set and print the performance.
         */
        EvalResult results = evaluate(network, validation_set, savedValues);
        cout << "Epoch " << epoch << ": validation loss " << results.loss
             << ", accuracy " << results.accuracy * 100 << "%" << endl;

        if (results.loss < best_validation_loss) {
            // new best, so save a copy of this network and reset the counter.
            best_validation_loss = results.loss;
            best_network = network;
            epochs_without_improvement = 0;
        } else {
            /*
             * The validation loss bounces around a little from epoch to epoch, so one bad
             * epoch doesn't mean we're overfitting. We only stop once it's been "patience"
             * epochs in a row without beating the best loss.
             */
            epochs_without_improvement++;
            if (epochs_without_improvement >= patience) {
                break;
            }
        }

        epoch++;
    }

    // the last few epochs made the network worse, so go back to the best one we saw.
    network = best_network;
}



// Processes the "train" command: builds a random network and trains it on the training set.
int cmd_train(const Args& args) {
    Dataset train = load_mnist(DataDir, TrainPrefix);
    mt19937 rng(42); // fixed seed, so every run gives the same results

    /*
     * 784 inputs, then 3 hidden layers that get smaller as we go (256, 128, 64), and
     * then 47 outputs (one output neuron for each character in LabelChars).
     */
    Network net;
    net.sizes = {train.rows * train.cols, 256, 128, 64, 47};
    net.numLayers = net.sizes.size();

    init_network(net, rng);
    gradientDescent(net, train, rng, option(args, "batch", 10), option(args, "lr", 3.0)); // defaults: batch size 10, learning rate 3.0

    return 0;
}

int main(int argc, char* argv[]) {
    const Args args(argv + 1, argv + argc); // fills the args vector.

    if (!args.empty() && args[0] == "show") {
        return cmd_show(args);
    }
    if (!args.empty() && args[0] == "train") {
        return cmd_train(args);
    }
    cerr << "usage: ./mnist show [--index N]\n"
         << "       ./mnist train [--batch N] [--lr X]\n";

    return 0;
}
