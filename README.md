# pdrl-mri

Source code for paper "Prompting Distributionally Robust Image Classifiers to Enhance Stroke Diagnosis in Accelerated MRI."


**Basic environment:**

Python:

python==3.8.5; pytorch==1.11.0; torchvision==0.12.0; fastmri==0.1.1

MATLAB:

MATLAB version R2022a; CVX v2.2; SDPT3 v4.0


**Code:**

"data_preprocessing/": for adding k-space undersampling perturbations (GU and CU) to MR images.

"pdrl/": P-DRL model training for ResNet-18 models.


Modified torchvision ResNet:

The training code ("pdrl/mlp_train_mnist_StopGradVer.py") uses the ResNet-18 of torchvision 0.12.0, with a small modification so that forward() returns both the logits and the 512-dimensional feature vector before the final fc layer:

```python
logits, repr_ = resnet18(pretrained=True)(x)
```

To apply it, edit "torchvision/models/resnet.py" in the site-packages of your environment, and change the end of ResNet._forward_impl() from

```python
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x
```

to

```python
        x = self.avgpool(x)
        x = torch.flatten(x, 1)

        repr_ = x

        x = self.fc(x)

        return x, repr_
```

The rest of the file is unchanged. Since this modification affects every torchvision ResNet in the environment, we recommend using a dedicated environment.

