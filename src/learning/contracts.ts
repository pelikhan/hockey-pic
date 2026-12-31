export interface CullingDecision {
  id: string;
  schemaVersion: number;
  timestamp: string;
  gameId: string;
  photoId: string;
  burstId?: string;
  operationId: string;
  action: "pick" | "reject" | "reject_blurry" | "reject_wrong_team" | "reject_duplicate" | "rate" |
    "restore" | "replace" | "prefer" | "confirm" | "undo" | "redo" |
    "group_confirm" | "group_relabel" | "group_reject" | "group_remove_subject" |
    "group_set_primary" | "group_exceptional" | "group_crop_disable" |
    "confirm_panoramic" | "reject_panoramic" | "disable_panoramic_crop" | "adjust_panoramic_crop";
  rating?: number;
  groupCategory?: string;
  preferredOver?: string[];
  tie?: boolean;
  reversesDecisionId?: string;
  context: {
    surface: "gallery" | "loupe" | "burst";
    modelVersion?: string;
    pipelineVersion: string;
    suggestedScore?: number;
    suggestedRank?: number;
    automaticallySelected: boolean;
    selectionReason?: string;
    sampling?: { strategy: string; probability?: number; order: number };
  };
}

export interface HistoricalObservation {
  photoId: string;
  gameId: string;
  source: "retained_original" | "published_export" | "edited_export" | "unknown_retained";
  label: "positive";
  importedAt: string;
  featureVersion: string;
  originalPhotoId?: string;
}

export interface PhotoFeatures {
  photoId: string;
  featureVersion: string;
  encoderId: string;
  preprocessingVersion: string;
  fullFrameEmbedding?: Float32Array;
  playerEmbedding?: Float32Array;
  numericalFeatures: Float32Array;
  missingFeatures: Uint8Array;
  provenance: {
    poseAvailable: boolean;
    semanticModelAvailable: boolean;
    playerCropAvailable: boolean;
    editedDerivative: boolean;
  };
}

export interface HistoricalAffinity {
  fullFrameSimilarity: number;
  playerSimilarity?: number;
  nearestExamples: string[];
  nearestCluster?: string;
  novelty: number;
  support: number;
  confidence: number;
}

export interface TrainingSample {
  gameId: string;
  photoId: string;
  burstId?: string;
  features: PhotoFeatures;
  historical?: boolean;
  editorial?: number;
  technical?: number;
  exceptional?: number;
  weight: number;
  pairs?: { alternativePhotoId: string; tie: boolean; weight: number }[];
  baseline?: number;
  capturedAt?: number;
  rink?: string;
  team?: string;
  stage?: string;
  frozenScore?: number;
}

export interface PersonalizedPrediction {
  modelId: string;
  technicalQuality?: number;
  editorialPreference?: number;
  historicalAffinity?: number;
  burstPreference?: number;
  exceptionalProbability?: number;
  confidence: number;
  novelty: number;
  contribution: number;
}
