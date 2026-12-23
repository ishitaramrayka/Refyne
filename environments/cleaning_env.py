
import gymnasium as gym
from gymnasium import spaces

import numpy as np

from cleaning.corruption import DataCorruptor
from cleaning.profiler import DataProfiler
from cleaning.transformations import (
    DataTransformer,
    CleaningAction
)
from cleaning.quality import DataQualityEvaluator


class DataCleaningEnv(gym.Env):

    def __init__(
        self,
        dataset,
        max_columns=10,
        max_steps=30,
        corruption_config=None
    ):

        super().__init__()

        if dataset.empty:
            raise ValueError("Dataset cannot be empty.")

        if len(dataset.columns) > max_columns:
            raise ValueError(
                "Dataset exceeds maximum supported columns."
            )

        if not dataset.columns.is_unique:
            raise ValueError(
                "Dataset column names must be unique."
            )

        if max_steps <= 0 or max_columns <= 0:
            raise ValueError(
                "Maximum steps and columns must be positive."
            )

        self.original_dataset = (
            dataset.copy().reset_index(drop=True)
        )

        self.max_columns = max_columns
        self.max_steps = max_steps

        self.corruption_config = (
            corruption_config
            if corruption_config is not None
            else {}
        )

        self.profiler = DataProfiler()
        self.transformer = DataTransformer()
        self.evaluator = DataQualityEvaluator()

        self.column_actions = [
            CleaningAction.MEAN_IMPUTATION,
            CleaningAction.MEDIAN_IMPUTATION,
            CleaningAction.MODE_IMPUTATION,
            CleaningAction.DROP_MISSING,
            CleaningAction.CLIP_OUTLIERS,
            CleaningAction.CORRECT_DTYPE,
            CleaningAction.STANDARDIZE_CATEGORIES
        ]

        self.num_column_actions = len(
            self.column_actions
        )

        self.num_actions = (
            self.max_columns
            * self.num_column_actions + 2
        )

        self.action_space = spaces.Discrete(
            self.num_actions
        )

        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.max_columns * 7 + 6,),
            dtype=np.float32
        )

        self.current_dataset = None
        self.current_step = 0
        self.total_reward = 0.0
        self.initial_rows = 0
        self.history = []


    def _get_observation(self):

        profile = self.profiler.profile_dataset(
            self.current_dataset
        )

        quality = self.evaluator.evaluate(
            self.current_dataset
        )

        observation = []

        for column in self.current_dataset.columns:

            stats = profile["columns"][column]

            observation.extend([
                stats["missing_ratio"],
                stats["unique_ratio"],
                stats["outlier_ratio"],
                stats["formatting_ratio"],
                stats["is_numeric"],
                np.tanh(stats["skewness"]),
                1.0
            ])

        # Pad unused column slots.
        remaining_columns = (
            self.max_columns
            - len(self.current_dataset.columns)
        )

        observation.extend(
            [0.0] * remaining_columns * 7
        )

        observation.extend([
            profile["missing_ratio"],
            profile["duplicate_ratio"],
            profile["numeric_ratio"],
            quality["quality_score"],

            max(
                0.0,
                1.0 - self.current_step / self.max_steps
            ),

            min(
                1.0,
                len(self.current_dataset)
                / max(1, self.initial_rows)
            )
        ])

        return np.asarray(
            observation,
            dtype=np.float32
        )


    def _decode_action(self, action):

        column_action_count = (
            self.max_columns
            * self.num_column_actions
        )

        if action == column_action_count:

            return (
                CleaningAction.REMOVE_DUPLICATES,
                None
            )

        if action == column_action_count + 1:

            return (
                CleaningAction.FINISH,
                None
            )

        column_index = (
            action // self.num_column_actions
        )

        operation_index = (
            action % self.num_column_actions
        )

        operation = self.column_actions[
            operation_index
        ]

        if column_index >= len(
            self.current_dataset.columns
        ):
            return operation, None

        column = self.current_dataset.columns[
            column_index
        ]

        return operation, column


    def _get_info(self):

        quality = self.evaluator.evaluate(
            self.current_dataset
        )

        return {
            "step": self.current_step,
            "rows": len(self.current_dataset),
            "quality_score": quality["quality_score"],
            "quality_details": quality,
            "total_reward": self.total_reward
        }


    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        corruption_seed = int(
            self.np_random.integers(0, 2**32)
        )

        corruptor = DataCorruptor(
            seed=corruption_seed
        )

        self.current_dataset = corruptor.corrupt(
            self.original_dataset,
            **self.corruption_config
        )

        self.current_step = 0
        self.total_reward = 0.0
        self.initial_rows = len(
            self.current_dataset
        )

        self.history = []

        return (
            self._get_observation(),
            self._get_info()
        )


    def step(self, action):

        if not self.action_space.contains(action):
            raise ValueError("Invalid action ID.")

        self.current_step += 1

        operation, column = self._decode_action(
            int(action)
        )

        terminated = False
        truncated = False
        reward_details = {}

        before = self.current_dataset.copy()

        if operation == CleaningAction.FINISH:

            quality = self.evaluator.evaluate(
                self.current_dataset
            )["quality_score"]

            # Penalize unresolved quality issues.
            reward = -2.0 * (1.0 - quality)

            terminated = True

        elif (
            column is None
            and operation != CleaningAction.REMOVE_DUPLICATES
        ):

            reward = -0.5

            reward_details = {
                "invalid_action": True
            }

        else:

            self.current_dataset = (
                self.transformer.apply(
                    self.current_dataset,
                    operation,
                    column
                )
            )

            reward, reward_details = (
                self.evaluator.calculate_reward(
                    before,
                    self.current_dataset
                )
            )

        # Prevent an empty dataset from being
        # treated as a successful result.
        if self.current_dataset.empty:

            reward -= 5.0
            terminated = True

        if (
            self.current_step >= self.max_steps
            and not terminated
        ):
            truncated = True

        self.total_reward += reward

        info = self._get_info()

        info.update({
            "action": int(action),
            "operation": operation.name,
            "column": column,
            "reward": float(reward),
            "reward_details": reward_details
        })

        self.history.append(info.copy())

        return (
            self._get_observation(),
            float(reward),
            terminated,
            truncated,
            info
        )


    def render(self):

        info = self._get_info()

        print(
            f"Step: {info['step']} | "
            f"Quality: {info['quality_score']:.3f} | "
            f"Rows: {info['rows']} | "
            f"Reward: {info['total_reward']:.3f}"
        )
