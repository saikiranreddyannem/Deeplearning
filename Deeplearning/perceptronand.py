
# Initialize weights and bias
w1, w2 = 1, 1
bias = -1.5

# Step activation function
def step(z):
    return 1 if z > 0 else 0

# Perceptron function
def perceptron(x1, x2):
    z = w1 * x1 + w2 * x2 + bias
    return step(z)

# Main function
def main():
    print("x1 x2 |  Z  | Output")
    print("--------------------")

    for x1 in (0, 1):
        for x2 in (0, 1):
            z = w1 * x1 + w2 * x2 + bias
            output = perceptron(x1, x2)
            print(f" {x1}  {x2}  | {z:4.1f} |   {output}")

# Program execution
if __name__ == "__main__":
    main()
