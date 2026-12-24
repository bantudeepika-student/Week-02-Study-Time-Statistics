# Calculation notebook

Hours: [1, 1.5, 2, 2.5, 3, 3.5, 4, 5]; marks: [42, 48, 55, 62, 68, 74, 81, 88].

Mean hours = 22.5 / 8 = 2.8125.
Median = (2.5 + 3) / 2 = 2.75.
Sum of squared deviations from 2.8125 = 12.46875.
Population variance = 12.46875 / 8 = 1.55859375.
Sample variance = 12.46875 / 7 = 1.78125.
Population standard deviation = sqrt(1.55859375) = 1.248437 (rounded).
Sample standard deviation = sqrt(1.78125) = 1.334635 (rounded).

Dot product = 42 + 72 + 110 + 155 + 204 + 259 + 324 + 440 = 1606.
Mean marks = 518 / 8 = 64.75.
Population covariance = sum((hours - 2.8125)*(marks - 64.75))/8 = 149.125/8 = 18.640625.
Sample covariance = 149.125/7 = 21.303571 (rounded).
Pearson correlation = covariance / (population std of hours * population std of marks) = 0.994997 (rounded).

## Gradient descent
Scale hours by 5 and marks by 100. Let x = hours/5, y = marks/100.
Model prediction = w*x; loss L(w) = mean((w*x-y)^2).
Gradient = 2*mean(x*(w*x-y)).
Start w=0 for each rate; update w = w - rate*gradient.
At w=0, gradient = -2*mean(x*y) = -0.803.
For rate 0.1, first weight = 0 - 0.1*(-0.803) = 0.0803.
Initial loss = mean(y^2) = 0.441775.
First loss for rate 0.1 = 0.379736 (rounded).
See outputs/gradient_descent_history.csv for each step.
