w1,w2=1,1
bias=-0.5
def step(z):
    return 1 if z>0 else 0
def perceptron(w1,w2):
    z=w1*x1+w2*x2+bias
    return step(z)
x1,x2=1,0
def main():
    print("x1 x2 |  Z  |  output")
    for x1 in (0,1):
        for x2 in (0,1):
            z=w1*x1+w2*x2+bias
            print(f"{x1}  {x2}   |  {z:4.1f}   |   {perceptron(x1,x2)}")


#print(perceptron(w1,w2))
if __name__ == "__main__":
    main()