package com.example.project;

import androidx.appcompat.app.AppCompatActivity;

import android.os.Bundle;
import android.widget.Button;
import android.widget.EditText;
import android.widget.TextView;
import android.util.Log;

import retrofit2.Call;
import retrofit2.Callback;
import retrofit2.Response;

public class MainActivity extends AppCompatActivity {

    private static final String TAG = "Cyberbullying";

    EditText inputText;
    Button checkBtn;
    TextView resultText;
    ApiService apiService;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        // Initialize UI components
        inputText = findViewById(R.id.inputText);
        checkBtn = findViewById(R.id.checkBtn);
        resultText = findViewById(R.id.resultText);

        // Initialize Retrofit client
        apiService = RetrofitClient.getClient().create(ApiService.class);

        // Button click listener
        checkBtn.setOnClickListener(v -> checkText());
    }

    private void checkText() {
        String text = inputText.getText().toString().trim();

        // Validation
        if (text.isEmpty()) {
            resultText.setText("⚠️ Please enter some text");
            return;
        }

        resultText.setText("🔄 Checking..."); // Show loading state

        // Create request
        RequestModel request = new RequestModel(text);

        // Make API call
        apiService.getPrediction(request).enqueue(new Callback<ResponseModel>() {
            @Override
            public void onResponse(Call<ResponseModel> call, Response<ResponseModel> response) {
                if (response.isSuccessful() && response.body() != null) {
                    ResponseModel responseBody = response.body();

                    Log.d(TAG, "Response received: " + responseBody.getPrediction());

                    String prediction = responseBody.getPrediction().trim().toLowerCase();

                    // Check prediction result
                    if (prediction.equals("bullying")) {
                        resultText.setText("⚠️ Cyberbullying Detected!\n\n'" + text + "'");
                        resultText.setTextColor(getResources().getColor(android.R.color.holo_red_light));
                    } else if (prediction.equals("not_bullying")) {
                        resultText.setText("✅ Safe Text\n\n'" + text + "'");
                        resultText.setTextColor(getResources().getColor(android.R.color.holo_green_light));
                    } else {
                        resultText.setText("❓ Unknown result: " + prediction);
                        resultText.setTextColor(getResources().getColor(android.R.color.holo_orange_light));
                    }
                } else {
                    Log.e(TAG, "Response error: " + response.code());
                    resultText.setText("❌ Server error: " + response.code());
                    resultText.setTextColor(getResources().getColor(android.R.color.holo_red_light));
                }
            }

            @Override
            public void onFailure(Call<ResponseModel> call, Throwable t) {
                Log.e(TAG, "Network error: " + t.getMessage(), t);
                resultText.setText("❌ Network Error:\n" + t.getMessage());
                resultText.setTextColor(getResources().getColor(android.R.color.holo_red_light));

                // Print full stack trace for debugging
                t.printStackTrace();
            }
        });
    }
}