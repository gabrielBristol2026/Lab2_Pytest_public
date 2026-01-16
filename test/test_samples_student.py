# tests/test_samples_student.py - PyTest tests for CIFAR-10 training code (Student Version)
#
# Instructions:
# This file contains test functions with empty bodies for you to complete.
# Each test has a docstring explaining what you need to test.
# Replace the `pass` statement with your implementation.
# Use `assert` statements to verify expected behavior.

import torch
import pytest
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import FakeData
from torchvision import transforms

from train_model import CifarNet, TrainConfig, train_model, make_cifar10_train_loader, _default_device


# =============================================================================
# FIXTURES (provided for you)
# =============================================================================

# Fixture: create a fresh CifarNet model for each test
@pytest.fixture
def model():
    return CifarNet()


# Fixture: create a dummy dataset and DataLoader for tests
@pytest.fixture
def dummy_data():
    """
    Use torchvision FakeData to avoid downloading CIFAR-10 in tests.
    It matches CIFAR-10 shape (3x32x32) and 10 classes.
    """
    tfm = transforms.ToTensor()
    dataset = FakeData(
        size=32,                       # small dataset for fast tests
        image_size=(3, 32, 32),
        num_classes=10,
        transform=tfm,
    )
    return DataLoader(dataset, batch_size=8, shuffle=False)


@pytest.fixture
def fixed_batch_loader():
    """
    A tiny deterministic dataset built from fixed tensors.
    Helpful for tests that need stable behavior without any randomness from FakeData.
    """
    torch.manual_seed(0)
    x = torch.randn(16, 3, 32, 32)
    y = torch.randint(0, 10, (16,))
    return DataLoader(TensorDataset(x, y), batch_size=16, shuffle=False)


# =============================================================================
# TEST FUNCTIONS (complete these!)
# =============================================================================

def test_model_output_shape(model):
    """
    Test that the model produces the correct output shape.

    TODO:
    1. Create a random input tensor with shape (batch_size, 3, 32, 32) where batch_size = 4
    2. Pass the input through the model
    3. Assert that the output shape is (batch_size, 10) - use output.shape
    4. remove the pass line

    Hint: Use torch.randn() to create random tensors.
          Use output.shape to get the shape of the output
    """
    # YOUR CODE HERE
    pass


@pytest.mark.parametrize("batch_size", [1, 2, 4, 8])
def test_model_output_shape_various_batch_sizes(model, batch_size):
    """
    Test that the model handles various batch sizes correctly.

    TODO:
    1. Create a random input tensor with shape (batch_size, 3, 32, 32)
    2. Pass the input through the model
    3. Assert that the output shape is (batch_size, 10)
    4. remove the pass line

    Note: The batch_size parameter is provided by pytest's parametrize decorator.
    """
    # YOUR CODE HERE
    pass


def test_model_output_dtype_is_float(model):
    """
    Test that the model's output is a floating-point tensor.

    TODO:
    1. Create a random input tensor with shape (2, 3, 32, 32)
    2. Pass the input through the model
    3. Assert that the output dtype is a floating-point type
    4. remove the pass line

    Hint: Use `out.dtype.is_floating_point` to check if a tensor is floating-point.
    """
    # YOUR CODE HERE
    pass


def test_training_loop_runs(model, dummy_data):
    """
    Test that the training loop completes without errors.

    TODO:
    1. Create a TrainConfig with num_epochs=1, learning_rate=0.01, momentum=0.0, device="cpu"
    2. Call train_model() with the model, dummy_data, and config
    3. Assert that the returned object is an instance of CifarNet
    4. Assert that the returned model is the same object as the input model (trained in-place)
    5. remove the pass line

    Hint: Use `isinstance(obj, ClassName)` to check the type.
    Hint: Use `is` to check object identity.
    """
    # YOUR CODE HERE
    pass


def test_loss_is_finite_on_a_batch(model, fixed_batch_loader):
    """
    Test that the loss is a finite number (not NaN or Inf).

    TODO:
    1. Set the model to training mode with model.train()
    2. Get a batch of images and labels from fixed_batch_loader
       Hint: Use next(iter(fixed_batch_loader))
    3. Pass the images through the model to get logits
    4. Compute the cross-entropy loss between logits and labels
       Hint: Use torch.nn.functional.cross_entropy(logits, labels)
    5. Assert that the loss is finite
       Hint: Use torch.isfinite(loss).item()
    6. remove the pass line
    """
    # YOUR CODE HERE
    pass


def test_backward_produces_gradients(model, fixed_batch_loader):
    """
    Test that the backward pass produces non-zero gradients.

    TODO:
    1. Set the model to training mode
    2. Get a batch of images and labels from fixed_batch_loader
    3. Pass the images through the model to get logits
    4. Compute the cross-entropy loss
    5. Call loss.backward() to compute gradients
    6. Collect gradients from all parameters that require gradients
       Hint: [p.grad for p in model.parameters() if p.requires_grad]
    7. Assert that at least one gradient is not None
    9. remove the pass line

    Hint: Use any(g is not None for g in grads) to check for gradients.
    """
    # YOUR CODE HERE
    pass


def test_train_model_keeps_parameters_on_cpu_when_device_cpu(model, dummy_data):
    """
    Test that parameters remain on CPU when device is set to "cpu".

    TODO:
    1. Create a TrainConfig with num_epochs=1, device="cpu", momentum=0.0
    2. Call train_model() with the model, dummy_data, and config
    3. Assert that ALL model parameters are on the CPU device
    4. remove the pass line

    Hint: Use p.device.type to get the device type of a parameter.
    Hint: Use all() to check that a condition is true for all items.
    """
    # YOUR CODE HERE
    pass


def test_default_device_accepts_explicit_cpu():
    """
    Test that _default_device() correctly handles explicit "cpu" argument.

    TODO:
    1. Call _default_device("cpu")
    2. Assert that the returned object is a torch.device
    3. Assert that the device type is "cpu"
    4. remove the pass line

    Hint: Use isinstance(obj, torch.device) to check the type.
    """
    # YOUR CODE HERE
    pass

