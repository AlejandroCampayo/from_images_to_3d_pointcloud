import numpy as np

from core.utils import pi_inv


class FundamentalMatrix:
    def normalize_points(self, img_coordinates):
        centroid = np.mean(img_coordinates, axis=0)
        x_recentered = img_coordinates[:, 0] - centroid[0]
        y_recentered = img_coordinates[:, 1] - centroid[1]
        # Hartley normalization: mean distance should be sqrt(2)
        distances = np.sqrt(x_recentered ** 2 + y_recentered ** 2)
        mean_dist = np.mean(distances) + 1e-12  # Avoid division by zero
        s = np.sqrt(2.0) / mean_dist
        T = np.array([[s, 0, -centroid[0] * s], [0, s, -centroid[1] * s], [0, 0, 1]])

        normalised_coordinates = np.column_stack((img_coordinates, np.ones(len(img_coordinates))))
        normalised_coordinates = T @ normalised_coordinates.T
        normalised_coordinates = normalised_coordinates.T
        return normalised_coordinates, T

    def get_fundamental_matrix(self, correspondences):
        if correspondences.shape[0] <= 7:
            return None

        normalised_image_1_coordinates, T1 = self.normalize_points(correspondences[:, 0])
        normalised_image_2_coordinates, T2 = self.normalize_points(correspondences[:, 1])

        A = []
        for i in range(len(normalised_image_1_coordinates)):
            x1, y1 = normalised_image_1_coordinates[i][0], normalised_image_1_coordinates[i][1]
            x2, y2 = normalised_image_2_coordinates[i][0], normalised_image_2_coordinates[i][1]
            A.append([x2 * x1, x2 * y1, x2, y2 * x1, y2 * y1, y2, x1, y1, 1])

        A = np.array(A)
        U, S, Vt = np.linalg.svd(A)
        v = Vt.T
        fundamental_matrix = v[:, -1].reshape((3, 3))

        U, S, Vt = np.linalg.svd(fundamental_matrix)
        S = np.diag(S)
        S[2, 2] = 0

        final_fundamental_matrix = np.dot(U, np.dot(S, Vt))
        fundamental_matrix_unnormalized = np.dot(T2.T, np.dot(final_fundamental_matrix, T1))
        F = fundamental_matrix_unnormalized / fundamental_matrix_unnormalized[-1, -1]
        return F

    def calculate_error(self, x, x_dash, F):
        x = pi_inv(x)
        x_dash = pi_inv(x_dash)
        error = x_dash.T @ F @ x
        return abs(error)

    def get_ransac_fundamental_matrix(self, correspondences, num_iterations, threshold):
        correspondences = np.asarray(correspondences)
        if correspondences.shape[0] < 8:
            return None, np.empty((0, 2, 2))

        best_F = None
        best_inliers = np.empty((0, 2, 2))

        for _ in range(num_iterations):
            num_of_corres = correspondences.shape[0]
            random_indices = np.random.choice(num_of_corres, 8, replace=False)
            random_correspondences_8 = correspondences[random_indices, :]
            F = self.get_fundamental_matrix(random_correspondences_8)

            indices = []
            if F is not None:
                for i in range(num_of_corres):
                    error = self.calculate_error(correspondences[i, 0], correspondences[i, 1], F)
                    if error < threshold:
                        indices.append(i)

            if len(indices) > len(best_inliers):
                best_inliers = correspondences[indices]
                best_F = F

        if best_F is None:
            return None, np.empty((0, 2, 2))
        return best_F, best_inliers
