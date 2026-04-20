package com.example.project;

import retrofit2.Call;
import retrofit2.http.Body;
import retrofit2.http.POST;

public interface ApiService {

    @POST("predict")
    Call<ResponseModel> getPrediction(@Body RequestModel request);

}
