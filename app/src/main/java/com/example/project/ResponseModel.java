package com.example.project;

import com.google.gson.annotations.SerializedName;

public class ResponseModel {

    @SerializedName("prediction")
    private String prediction;

    @SerializedName("confidence")
    private double confidence;

    @SerializedName("status")
    private String status;

    // Constructors
    public ResponseModel() {
    }

    public ResponseModel(String prediction, double confidence, String status) {
        this.prediction = prediction;
        this.confidence = confidence;
        this.status = status;
    }

    // Getters and Setters
    public String getPrediction() {
        return prediction != null ? prediction.trim() : "";
    }

    public void setPrediction(String prediction) {
        this.prediction = prediction;
    }

    public double getConfidence() {
        return confidence;
    }

    public void setConfidence(double confidence) {
        this.confidence = confidence;
    }

    public String getStatus() {
        return status;
    }

    public void setStatus(String status) {
        this.status = status;
    }

    @Override
    public String toString() {
        return "ResponseModel{" +
                "prediction='" + prediction + '\'' +
                ", confidence=" + confidence +
                ", status='" + status + '\'' +
                '}';
    }
}
