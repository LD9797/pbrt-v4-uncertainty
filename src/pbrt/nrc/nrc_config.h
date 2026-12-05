#ifndef PBRT_NRC_CONFIG_H
#define PBRT_NRC_CONFIG_H

namespace pbrt::nrc {

// Default tiny-cuda-nn configuration for the Neural Radiance Cache.
// Embedded as constexpr to avoid runtime file I/O and ensure reproducible builds.
// Override with --nrc-config <file> at runtime if needed.
constexpr const char *kDefaultConfig = R"json({
    "loss": {
        "otype": "L2"
    },
    "optimizer": {
        "otype": "Adam",
        "learning_rate": 1e-2,
        "beta1": 0.9,
        "beta2": 0.99,
        "epsilon": 1e-15,
        "l2_reg": 1e-6
    },
    "encoding": {
        "otype": "Composite",
        "nested": [
            {
                "n_dims_to_encode": 3,
                "otype": "HashGrid",
                "n_levels": 16,
                "n_features_per_level": 2,
                "log2_hashmap_size": 19,
                "base_resolution": 16,
                "per_level_scale": 1.5
            },
            {
                "n_dims_to_encode": 3,
                "otype": "Frequency",
                "n_frequencies": 4
            },
            {
                "n_dims_to_encode": 3,
                "otype": "Frequency",
                "n_frequencies": 4
            },
            {
                "n_dims_to_encode": 3,
                "otype": "OneBlob",
                "n_bins": 4
            },
            {
                "n_dims_to_encode": 8,
                "otype": "Identity"
            },
            {
                "n_dims_to_encode": 3,
                "otype": "OneBlob",
                "n_bins": 4
            },
            {
                "otype": "Identity"
            }
        ]
    },
    "network": {
        "otype": "FullyFusedMLP",
        "activation": "ReLU",
        "output_activation": "None",
        "n_neurons": 64,
        "n_hidden_layers": 4
    }
})json";

}  // namespace pbrt::nrc
#endif  // PBRT_NRC_CONFIG_H