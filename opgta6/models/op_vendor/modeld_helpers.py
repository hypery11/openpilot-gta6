# ---------------------------------------------------------------------------
# Source: commaai/openpilot @ b1a662033f5ec5507b61be47322fa30e1504d8d8
#       openpilot/selfdrive/modeld/modeld.py         get_action_from_model(), constants
#       openpilot/selfdrive/modeld/fill_model_msg.py PublishState, hardBrakePredicted, confidence
# Copyright (c) 2018, Comma.ai, Inc.  MIT License (full text in LICENSE in this directory)
# Changes: capnp / cereal removed (log.ModelDataV2.Action replaced by dataclass Action;
#       fill_model_msg keeps only the hardBrakePredicted and confidence computation, now returned as values);
#       numeric logic kept line by line. Coordinates still follow openpilot conventions (curvature positive for right turns); conversion is in opgta6/models/openpilot.py.
# ---------------------------------------------------------------------------
from dataclasses import dataclass

import numpy as np

from .constants import ModelConstants, Plan, Meta
from .drive_helpers import get_accel_from_plan, should_stop, smooth_value, get_curvature_from_plan

LAT_SMOOTH_SECONDS = 0.0
LONG_SMOOTH_SECONDS = 0.3
MIN_LAT_CONTROL_SPEED = 0.3


@dataclass
class Action:
  """Stand-in for log.ModelDataV2.Action (field names kept from capnp)."""
  desiredCurvature: float = 0.0
  desiredAcceleration: float = 0.0
  shouldStop: bool = False


def get_action_from_model(model_output: dict[str, np.ndarray], prev_action: Action,
                          lat_action_t: float, long_action_t: float, v_ego: float) -> Action:
  if 'action' not in model_output:
    plan = model_output['plan'][0]
    desired_accel = get_accel_from_plan(plan[:,Plan.VELOCITY][:,0],
                                        plan[:,Plan.ACCELERATION][:,0],
                                        ModelConstants.T_IDXS,
                                        action_t=long_action_t)
    desired_curvature = get_curvature_from_plan(plan[:,Plan.T_FROM_CURRENT_EULER][:,2],
                                                plan[:,Plan.ORIENTATION_RATE][:,2],
                                                ModelConstants.T_IDXS,
                                                v_ego,
                                                lat_action_t)
  else:
    desired_accel = model_output['action'][0,1]
    desired_curvature = model_output['action'][0,0] / (max(2.5, v_ego))**2
  stop = should_stop(v_ego, desired_accel)
  desired_accel = smooth_value(desired_accel, prev_action.desiredAcceleration, LONG_SMOOTH_SECONDS)
  if v_ego > MIN_LAT_CONTROL_SPEED:
    desired_curvature = smooth_value(desired_curvature, prev_action.desiredCurvature, LAT_SMOOTH_SECONDS)
  else:
    desired_curvature = prev_action.desiredCurvature

  return Action(desiredCurvature=float(desired_curvature),
                desiredAcceleration=float(desired_accel),
                shouldStop=bool(stop))


class PublishState:
  def __init__(self):
    self.disengage_buffer = np.zeros(ModelConstants.CONFIDENCE_BUFFER_LEN*ModelConstants.DISENGAGE_WIDTH, dtype=np.float32)
    self.prev_brake_5ms2_probs = np.zeros(ModelConstants.FCW_5MS2_PROBS_WIDTH, dtype=np.float32)
    self.prev_brake_3ms2_probs = np.zeros(ModelConstants.FCW_3MS2_PROBS_WIDTH, dtype=np.float32)


def update_meta(net_output_data: dict[str, np.ndarray], publish_state: PublishState,
                vipc_frame_id: int) -> tuple[bool, str, float]:
  """The hardBrakePredicted and confidence sections of fill_model_msg().

  Returns (hard_brake_predicted, confidence_class, score); confidence_class in {"green","yellow","red"}.
  """
  publish_state.prev_brake_5ms2_probs[:-1] = publish_state.prev_brake_5ms2_probs[1:]
  publish_state.prev_brake_5ms2_probs[-1] = net_output_data['meta'][0,Meta.HARD_BRAKE_5][0]
  publish_state.prev_brake_3ms2_probs[:-1] = publish_state.prev_brake_3ms2_probs[1:]
  publish_state.prev_brake_3ms2_probs[-1] = net_output_data['meta'][0,Meta.HARD_BRAKE_3][0]
  hard_brake_predicted = (publish_state.prev_brake_5ms2_probs > ModelConstants.FCW_THRESHOLDS_5MS2).all() and \
    (publish_state.prev_brake_3ms2_probs > ModelConstants.FCW_THRESHOLDS_3MS2).all()

  # confidence
  if vipc_frame_id % (2*ModelConstants.MODEL_RUN_FREQ) == 0:
    # any disengage prob
    brake_disengage_probs = net_output_data['meta'][0,Meta.BRAKE_DISENGAGE]
    gas_disengage_probs = net_output_data['meta'][0,Meta.GAS_DISENGAGE]
    steer_override_probs = net_output_data['meta'][0,Meta.STEER_OVERRIDE]
    any_disengage_probs = 1-((1-brake_disengage_probs)*(1-gas_disengage_probs)*(1-steer_override_probs))
    # independent disengage prob for each 2s slice
    ind_disengage_probs = np.r_[any_disengage_probs[0], np.diff(any_disengage_probs) / (1 - any_disengage_probs[:-1])]
    # rolling buf for 2, 4, 6, 8, 10s
    publish_state.disengage_buffer[:-ModelConstants.DISENGAGE_WIDTH] = publish_state.disengage_buffer[ModelConstants.DISENGAGE_WIDTH:]
    publish_state.disengage_buffer[-ModelConstants.DISENGAGE_WIDTH:] = ind_disengage_probs

  score = 0.
  for i in range(ModelConstants.DISENGAGE_WIDTH):
    score += publish_state.disengage_buffer[i*ModelConstants.DISENGAGE_WIDTH+ModelConstants.DISENGAGE_WIDTH-1-i].item() / ModelConstants.DISENGAGE_WIDTH
  if score < ModelConstants.RYG_GREEN:
    confidence = "green"
  elif score < ModelConstants.RYG_YELLOW:
    confidence = "yellow"
  else:
    confidence = "red"
  return bool(hard_brake_predicted), confidence, float(score)
