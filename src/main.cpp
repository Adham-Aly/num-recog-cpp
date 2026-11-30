#include <cstdio>
#include <iostream>
#include <string>
#include <vector>
#include <cmath>
#include "cli_helpers.hpp"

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

double sigmoid(double z) {
    return 1.0 / (1.0 + exp(-z));
}

double sigmoidPrime(double z) {
    double s = sigmoid(z);
    return s * (1.0 - s);
}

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
    vector<vec> zBar(layers);

    for (int i = layers - 1; i > 0; i--) {
        zBar[i] = vec(net.sizes[i]);
        vec aBar(net.sizes[i]);
        if (i == layers - 1) {
            for (int j = 0; j < net.sizes[i]; j++) {
                aBar[j] = saved.a[i][j] - y[j];
            }
        } else {
            for (int j = 0; j < net.sizes[i]; j++) {
                aBar[j] = 0;
                for (int k = 0; k < net.sizes[i + 1]; k++) {
                    aBar[j] += zBar[i + 1][k] * net.weightsMatrices[i + 1][k][j];
                }
            }
        }

        for (int j = 0; j < net.sizes[i]; j++) {
            zBar[i][j] = aBar[j] * sigmoidPrime(saved.z[i][j]);
            gradients.bAdjoint[i][j] = zBar[i][j];

            for (int k = 0; k < net.sizes[i - 1]; k++) {
                gradients.wAdjoint[i][j][k] = zBar[i][j] * saved.a[i - 1][k];
            }
        }
    }
}

int main(int argc, char* argv[]) {
    const Args args(argv + 1, argv + argc); // fills the args vector.

    if (!args.empty() && args[0] == "show") {
        return cmd_show(args);
    }
    cerr << "usage: ./mnist show [--index N]\n";

    return 0;
}
