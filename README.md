# Repository Coverage

[Full report](https://htmlpreview.github.io/?https://github.com/alan-turing-institute/cryocast/blob/python-coverage-comment-action-data/htmlcov/index.html)

| Name                                                               |    Stmts |     Miss |   Cover |   Missing |
|------------------------------------------------------------------- | -------: | -------: | ------: | --------: |
| cryocast/\_\_init\_\_.py                                           |        9 |        0 |    100% |           |
| cryocast/callbacks/\_\_init\_\_.py                                 |        7 |        0 |    100% |           |
| cryocast/callbacks/activation\_saver.py                            |       97 |        0 |    100% |           |
| cryocast/callbacks/ema\_weight\_averaging\_callback.py             |       25 |        0 |    100% |           |
| cryocast/callbacks/media\_logging\_callback.py                     |      178 |        2 |     99% |   385-386 |
| cryocast/callbacks/metric\_summary\_callback.py                    |      108 |        1 |     99% |        94 |
| cryocast/callbacks/prediction\_writer.py                           |      210 |       19 |     91% |72-75, 80-81, 165-169, 283-284, 344-348, 350-354, 373, 396-397, 413-417 |
| cryocast/callbacks/unconditional\_checkpoint.py                    |       28 |        0 |    100% |           |
| cryocast/cli/\_\_init\_\_.py                                       |        2 |        0 |    100% |           |
| cryocast/cli/checkpoint.py                                         |       22 |        1 |     95% |        64 |
| cryocast/cli/datasets.py                                           |       53 |        1 |     98% |       129 |
| cryocast/cli/evaluate.py                                           |       26 |        3 |     88% | 36-41, 93 |
| cryocast/cli/feature\_importance.py                                |       15 |        1 |     93% |        26 |
| cryocast/cli/hydra.py                                              |       29 |        0 |    100% |           |
| cryocast/cli/main.py                                               |       41 |        1 |     98% |        77 |
| cryocast/cli/sweep.py                                              |       98 |        1 |     99% |       230 |
| cryocast/cli/train.py                                              |       22 |        1 |     95% |        62 |
| cryocast/compatibility/\_\_init\_\_.py                             |        4 |        0 |    100% |           |
| cryocast/compatibility/anemoi/\_\_init\_\_.py                      |        2 |        0 |    100% |           |
| cryocast/compatibility/anemoi/patch\_collect\_analytics.py         |        9 |        0 |    100% |           |
| cryocast/compatibility/lightning/\_\_init\_\_.py                   |        9 |        0 |    100% |           |
| cryocast/compatibility/lightning/xpu\_accelerator.py               |       72 |       39 |     46% |35-42, 55, 60-62, 77-111, 125-127, 133, 144-147, 152 |
| cryocast/compatibility/torch/\_\_init\_\_.py                       |        4 |        0 |    100% |           |
| cryocast/compatibility/torch/patch\_interpolate\_antialias.py      |       11 |        8 |     27% |     14-26 |
| cryocast/compatibility/torch/patch\_open\_file\_limit.py           |       18 |        2 |     89% |     34-35 |
| cryocast/compatibility/torch/patch\_parameter\_deepcopy.py         |       12 |        7 |     42% |     16-28 |
| cryocast/config/\_\_init\_\_.py                                    |        0 |        0 |    100% |           |
| cryocast/data/\_\_init\_\_.py                                      |        5 |        0 |    100% |           |
| cryocast/data/calendar\_day\_climatology.py                        |       40 |        0 |    100% |           |
| cryocast/data/combined\_dataset.py                                 |       77 |        0 |    100% |           |
| cryocast/data/common\_data\_module.py                              |      183 |        6 |     97% |267-268, 286-292, 445 |
| cryocast/data/single\_dataset.py                                   |      171 |        1 |     99% |       354 |
| cryocast/data/variable\_selection.py                               |       50 |        0 |    100% |           |
| cryocast/exceptions.py                                             |        8 |        0 |    100% |           |
| cryocast/feature\_importance.py                                    |       26 |        0 |    100% |           |
| cryocast/geotools/\_\_init\_\_.py                                  |       11 |        0 |    100% |           |
| cryocast/geotools/geographic\_field.py                             |       45 |        0 |    100% |           |
| cryocast/geotools/geographic\_grid.py                              |       76 |        0 |    100% |           |
| cryocast/geotools/geographic\_metadata.py                          |       88 |        0 |    100% |           |
| cryocast/geotools/grid\_factory.py                                 |       44 |        0 |    100% |           |
| cryocast/geotools/regrid\_forecast.py                              |       74 |        0 |    100% |           |
| cryocast/geotools/reproject.py                                     |       26 |        0 |    100% |           |
| cryocast/ingestion/\_\_init\_\_.py                                 |        2 |        0 |    100% |           |
| cryocast/ingestion/data\_downloader.py                             |      144 |       52 |     64% |67-68, 105-145, 149-166, 195, 200-203, 212-214, 223-224, 238-248 |
| cryocast/ingestion/downloaders.py                                  |       11 |        0 |    100% |           |
| cryocast/ingestion/filters/\_\_init\_\_.py                         |       13 |        0 |    100% |           |
| cryocast/ingestion/filters/nan\_to\_num\_filter.py                 |       12 |        0 |    100% |           |
| cryocast/ingestion/filters/reproject\_filter.py                    |       33 |        0 |    100% |           |
| cryocast/ingestion/filters/set\_geography\_filter.py               |       21 |        0 |    100% |           |
| cryocast/ingestion/postprocessors/\_\_init\_\_.py                  |        4 |        0 |    100% |           |
| cryocast/ingestion/postprocessors/composite.py                     |        9 |        0 |    100% |           |
| cryocast/ingestion/postprocessors/ipostprocessor.py                |        8 |        0 |    100% |           |
| cryocast/ingestion/postprocessors/status\_flag\_mask\_generator.py |       46 |        5 |     89% |41-42, 52-53, 66 |
| cryocast/ingestion/postprocessors/synthetic\_mask\_generator.py    |       24 |        2 |     92% |     26-27 |
| cryocast/ingestion/preprocessors/\_\_init\_\_.py                   |        2 |        0 |    100% |           |
| cryocast/ingestion/preprocessors/composite.py                      |        9 |        0 |    100% |           |
| cryocast/ingestion/preprocessors/ipreprocessor.py                  |        8 |        0 |    100% |           |
| cryocast/ingestion/sources/\_\_init\_\_.py                         |       24 |        0 |    100% |           |
| cryocast/ingestion/sources/argo.py                                 |       89 |        7 |     92% |60-61, 234-240 |
| cryocast/ingestion/sources/ftp.py                                  |       43 |        0 |    100% |           |
| cryocast/ingestion/sources/lazy\_argopy.py                         |       13 |        2 |     85% |     29-30 |
| cryocast/ingestion/sources/synthetic.py                            |       27 |       10 |     63% |33-42, 50-88 |
| cryocast/loggers/\_\_init\_\_.py                                   |        2 |        0 |    100% |           |
| cryocast/loggers/local\_file\_logger.py                            |       57 |        0 |    100% |           |
| cryocast/losses/\_\_init\_\_.py                                    |        5 |        0 |    100% |           |
| cryocast/losses/amse\_loss.py                                      |      154 |       17 |     89% |282-286, 289-290, 295-316 |
| cryocast/losses/build\_loss.py                                     |       16 |        0 |    100% |           |
| cryocast/losses/lead\_time\_weighted\_loss.py                      |       48 |        0 |    100% |           |
| cryocast/losses/rmse\_loss.py                                      |       11 |        0 |    100% |           |
| cryocast/metrics/\_\_init\_\_.py                                   |       12 |        0 |    100% |           |
| cryocast/metrics/base\_daily\_metric.py                            |       42 |        4 |     90% |56-60, 68, 81 |
| cryocast/metrics/base\_ice\_area\_metric.py                        |       37 |        3 |     92% |40, 77, 98 |
| cryocast/metrics/centroid\_error.py                                |       33 |        2 |     94% |     55-58 |
| cryocast/metrics/distance\_averaged\_iee.py                        |       34 |        1 |     97% |       105 |
| cryocast/metrics/fss.py                                            |       73 |        3 |     96% |133-136, 187 |
| cryocast/metrics/helpers.py                                        |       30 |        2 |     93% |    88, 98 |
| cryocast/metrics/icenet\_accuracy.py                               |       27 |        1 |     96% |        58 |
| cryocast/metrics/iiee.py                                           |       11 |        0 |    100% |           |
| cryocast/metrics/mae.py                                            |        7 |        0 |    100% |           |
| cryocast/metrics/rmse.py                                           |       10 |        0 |    100% |           |
| cryocast/metrics/sie.py                                            |       16 |        2 |     88% |     23-24 |
| cryocast/metrics/spatial\_mean\_trace.py                           |       11 |        0 |    100% |           |
| cryocast/metrics/ssim.py                                           |       45 |        2 |     96% |     56-57 |
| cryocast/model\_service/\_\_init\_\_.py                            |        4 |        0 |    100% |           |
| cryocast/model\_service/checkpoints.py                             |      124 |        0 |    100% |           |
| cryocast/model\_service/legacy\_checkpoints.py                     |      120 |        0 |    100% |           |
| cryocast/model\_service/model\_fitter.py                           |       91 |        0 |    100% |           |
| cryocast/model\_service/model\_service.py                          |      130 |        4 |     97% |53-54, 167-168 |
| cryocast/models/\_\_init\_\_.py                                    |        6 |        0 |    100% |           |
| cryocast/models/base\_model.py                                     |      155 |        0 |    100% |           |
| cryocast/models/climatology.py                                     |       17 |        0 |    100% |           |
| cryocast/models/common/\_\_init\_\_.py                             |       25 |        0 |    100% |           |
| cryocast/models/common/activation\_checkpointing.py                |       18 |        0 |    100% |           |
| cryocast/models/common/activations.py                              |        2 |        0 |    100% |           |
| cryocast/models/common/channel\_adaptor.py                         |       20 |        0 |    100% |           |
| cryocast/models/common/conv\_block\_common.py                      |       10 |        0 |    100% |           |
| cryocast/models/common/conv\_block\_downsample.py                  |       15 |        2 |     87% |     46-47 |
| cryocast/models/common/conv\_block\_upsample.py                    |       21 |        4 |     81% |56-57, 60-61 |
| cryocast/models/common/conv\_lstm\_cell.py                         |       28 |        0 |    100% |           |
| cryocast/models/common/conv\_norm\_act.py                          |       11 |        0 |    100% |           |
| cryocast/models/common/conv\_norm\_act\_upsample.py                |       12 |        0 |    100% |           |
| cryocast/models/common/exponential\_relaxation.py                  |       20 |        0 |    100% |           |
| cryocast/models/common/freezable.py                                |       22 |        0 |    100% |           |
| cryocast/models/common/gated\_attention.py                         |       55 |       14 |     75% |51-52, 126-132, 137-138, 142-144 |
| cryocast/models/common/glumb\_conv.py                              |       25 |        1 |     96% |        73 |
| cryocast/models/common/lite\_mla.py                                |       35 |        2 |     94% |     45-46 |
| cryocast/models/common/mask.py                                     |       26 |        2 |     92% |     53-57 |
| cryocast/models/common/normalisations.py                           |       22 |        2 |     91% |     15-16 |
| cryocast/models/common/normalised\_fold.py                         |       21 |        0 |    100% |           |
| cryocast/models/common/patchembed.py                               |       15 |        0 |    100% |           |
| cryocast/models/common/permute.py                                  |        9 |        0 |    100% |           |
| cryocast/models/common/res\_block.py                               |       18 |        0 |    100% |           |
| cryocast/models/common/residual\_downsample.py                     |       22 |        5 |     77% | 55-60, 78 |
| cryocast/models/common/residual\_upsample.py                       |       17 |        1 |     94% |        69 |
| cryocast/models/common/resizing\_interpolation.py                  |       15 |        0 |    100% |           |
| cryocast/models/common/restrict\_range.py                          |       16 |        0 |    100% |           |
| cryocast/models/common/skip\_connection.py                         |       24 |        2 |     92% |     68-69 |
| cryocast/models/common/time\_embed.py                              |       10 |        0 |    100% |           |
| cryocast/models/common/transformerblock.py                         |       14 |        0 |    100% |           |
| cryocast/models/common/weighted\_upsample.py                       |       18 |        0 |    100% |           |
| cryocast/models/ddpm.py                                            |      145 |        1 |     99% |       594 |
| cryocast/models/decoders/\_\_init\_\_.py                           |        6 |        0 |    100% |           |
| cryocast/models/decoders/base\_decoder.py                          |       20 |        2 |     90% |     64-65 |
| cryocast/models/decoders/cnn\_decoder.py                           |       46 |        4 |     91% |92-93, 153-154 |
| cryocast/models/decoders/deep\_compression\_decoder.py             |       44 |        6 |     86% |61-62, 64-65, 67-68 |
| cryocast/models/decoders/naive\_linear\_decoder.py                 |       17 |        0 |    100% |           |
| cryocast/models/decoders/piecewise\_decoder.py                     |       29 |        0 |    100% |           |
| cryocast/models/diffusion/\_\_init\_\_.py                          |        4 |        0 |    100% |           |
| cryocast/models/diffusion/gaussian\_diffusion.py                   |       54 |        2 |     96% |     46-50 |
| cryocast/models/diffusion/latent\_normaliser.py                    |       37 |        0 |    100% |           |
| cryocast/models/diffusion/unet\_diffusion.py                       |       82 |        1 |     99% |       272 |
| cryocast/models/encode\_process\_decode.py                         |      167 |        2 |     99% |   132-136 |
| cryocast/models/encoders/\_\_init\_\_.py                           |        8 |        0 |    100% |           |
| cryocast/models/encoders/base\_encoder.py                          |       42 |        2 |     95% |     84-85 |
| cryocast/models/encoders/cnn\_encoder.py                           |       27 |        0 |    100% |           |
| cryocast/models/encoders/deep\_compression\_encoder.py             |       44 |        6 |     86% |62-63, 65-66, 68-69 |
| cryocast/models/encoders/encoder\_collection.py                    |       47 |        7 |     85% |36-37, 44-48, 96-101 |
| cryocast/models/encoders/naive\_linear\_encoder.py                 |       17 |        0 |    100% |           |
| cryocast/models/encoders/piecewise\_encoder.py                     |       22 |        0 |    100% |           |
| cryocast/models/encoders/reprojection\_encoder.py                  |       38 |        0 |    100% |           |
| cryocast/models/finalisers/\_\_init\_\_.py                         |        2 |        0 |    100% |           |
| cryocast/models/finalisers/finaliser.py                            |       41 |        0 |    100% |           |
| cryocast/models/multistage/\_\_init\_\_.py                         |        6 |        0 |    100% |           |
| cryocast/models/multistage/decoder\_stage.py                       |       24 |        0 |    100% |           |
| cryocast/models/multistage/encoder\_stage.py                       |       26 |        0 |    100% |           |
| cryocast/models/multistage/extract\_stages.py                      |       28 |        2 |     93% |     47-51 |
| cryocast/models/multistage/processor\_stage.py                     |        5 |        0 |    100% |           |
| cryocast/models/multistage/training\_stage.py                      |        6 |        0 |    100% |           |
| cryocast/models/objectives/\_\_init\_\_.py                         |       15 |        0 |    100% |           |
| cryocast/models/objectives/latent\_objective.py                    |      102 |        3 |     97% |135-139, 248 |
| cryocast/models/objectives/physical\_objective.py                  |       10 |        0 |    100% |           |
| cryocast/models/objectives/training\_objective.py                  |        9 |        0 |    100% |           |
| cryocast/models/persistence.py                                     |       19 |        0 |    100% |           |
| cryocast/models/processors/\_\_init\_\_.py                         |        8 |        0 |    100% |           |
| cryocast/models/processors/base\_processor.py                      |       31 |        0 |    100% |           |
| cryocast/models/processors/conv\_lstm.py                           |       54 |        0 |    100% |           |
| cryocast/models/processors/diffusion.py                            |      136 |        0 |    100% |           |
| cryocast/models/processors/gsta.py                                 |       25 |        8 |     68% |76-77, 79, 115-126 |
| cryocast/models/processors/null.py                                 |       12 |        0 |    100% |           |
| cryocast/models/processors/unet.py                                 |       55 |        0 |    100% |           |
| cryocast/models/processors/vit.py                                  |       45 |        4 |     91% |42-43, 103-107 |
| cryocast/sweep/\_\_init\_\_.py                                     |        2 |        0 |    100% |           |
| cryocast/sweep/optuna\_sweep.py                                    |      137 |        2 |     99% |   221-222 |
| cryocast/sweep/parameters.py                                       |      111 |        1 |     99% |        79 |
| cryocast/sweep/sampler\_store.py                                   |       40 |        0 |    100% |           |
| cryocast/synthetic/\_\_init\_\_.py                                 |        2 |        0 |    100% |           |
| cryocast/synthetic/shapes.py                                       |       81 |        0 |    100% |           |
| cryocast/synthetic/trajectories.py                                 |       77 |        9 |     88% |180-191, 207-211 |
| cryocast/types/\_\_init\_\_.py                                     |        7 |        0 |    100% |           |
| cryocast/types/annotations.py                                      |       12 |        0 |    100% |           |
| cryocast/types/complex\_datatypes.py                               |      186 |        0 |    100% |           |
| cryocast/types/constants.py                                        |        6 |        0 |    100% |           |
| cryocast/types/enums.py                                            |       31 |        0 |    100% |           |
| cryocast/types/protocols.py                                        |       21 |        0 |    100% |           |
| cryocast/types/simple\_datatypes.py                                |       26 |        0 |    100% |           |
| cryocast/utils.py                                                  |       77 |        0 |    100% |           |
| cryocast/visualisations/\_\_init\_\_.py                            |        7 |        0 |    100% |           |
| cryocast/visualisations/dataset\_media\_writer.py                  |       46 |        0 |    100% |           |
| cryocast/visualisations/difference\_panel.py                       |       58 |        0 |    100% |           |
| cryocast/visualisations/land\_mask.py                              |       23 |        0 |    100% |           |
| cryocast/visualisations/matplotlib\_renderer.py                    |      139 |        1 |     99% |       288 |
| cryocast/visualisations/media\_annotator.py                        |       51 |        0 |    100% |           |
| cryocast/visualisations/media\_publisher.py                        |      115 |        1 |     99% |       182 |
| cryocast/visualisations/panel\_renderer.py                         |       88 |        2 |     98% |     61-62 |
| cryocast/visualisations/style\_resolver.py                         |       30 |        0 |    100% |           |
| **TOTAL**                                                          | **7399** |  **314** | **96%** |           |


## Setup coverage badge

Below are examples of the badges you can use in your main branch `README` file.

### Direct image

[![Coverage badge](https://raw.githubusercontent.com/alan-turing-institute/cryocast/python-coverage-comment-action-data/badge.svg)](https://htmlpreview.github.io/?https://github.com/alan-turing-institute/cryocast/blob/python-coverage-comment-action-data/htmlcov/index.html)

This is the one to use if your repository is private or if you don't want to customize anything.

### [Shields.io](https://shields.io) Json Endpoint

[![Coverage badge](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/alan-turing-institute/cryocast/python-coverage-comment-action-data/endpoint.json)](https://htmlpreview.github.io/?https://github.com/alan-turing-institute/cryocast/blob/python-coverage-comment-action-data/htmlcov/index.html)

Using this one will allow you to [customize](https://shields.io/endpoint) the look of your badge.
It won't work with private repositories. It won't be refreshed more than once per five minutes.

### [Shields.io](https://shields.io) Dynamic Badge

[![Coverage badge](https://img.shields.io/badge/dynamic/json?color=brightgreen&label=coverage&query=%24.message&url=https%3A%2F%2Fraw.githubusercontent.com%2Falan-turing-institute%2Fcryocast%2Fpython-coverage-comment-action-data%2Fendpoint.json)](https://htmlpreview.github.io/?https://github.com/alan-turing-institute/cryocast/blob/python-coverage-comment-action-data/htmlcov/index.html)

This one will always be the same color. It won't work for private repos. I'm not even sure why we included it.

## What is that?

This branch is part of the
[python-coverage-comment-action](https://github.com/marketplace/actions/python-coverage-comment)
GitHub Action. All the files in this branch are automatically generated and may be
overwritten at any moment.