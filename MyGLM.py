import numpy as np

class MyGLM:
    def __init__(self, family='binomial', max_iter=20, tol=12-16):
        """
        family: 'binomial' / 'poisson, binomial is default type
        max_iter: max iteration times for Newton's method
        tol: tolerance error
        self is to record
        """

        self.family = family    # record the type of the regression model
        self.max_iter = max_iter    # record the max iteration steps
        self.tol = tol    # record the tolerance value
        self.theta = None    # record the final model weight
        self.loss_history = []    # record the loss of each iteration

    def _link_inverse(self, eta):
        if self.family == 'binomial':
            # logic regression, use sigmoid function
            # use np.clip to avoid the explosion of the exponential
            return 1/ (1 + np.exp(-np.clip(eta, -20, 20)))
        elif self.family == 'poisson':
            # poisson regression, use exponential function
            return np.exp(np.clip(eta, -20,20))
        else:
            raise ValueError("The distribution type is not supported")

    def _compute_loss(self, X, y, eta):
        """compute the negative log likelihood loss"""
        p = self._link_inverse(eta)
        if self.family == 'binomial':
            p = np.clip(p, 1e-15, 1 - 1e-15)
            return -np.mean(y * np.log(p) + (1-y) * np.log(1 - p))

        elif self.family == 'poisson':
            return -np.mean(y * eta - p)


    def fit(self, X, y):
        """

        X: Eigenmatrix with shape (m, n)
        y: vector with shape (m, )
        :return:
        """


