package com.sign2speak.app.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.TextButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.sign2speak.app.MainViewModel

@Composable
fun PerfTestPanel(viewModel: MainViewModel, enabled: Boolean) {
    Row(
        modifier = Modifier.background(Color(0xE6141C27), RoundedCornerShape(8.dp)).padding(horizontal = 3.dp),
        horizontalArrangement = Arrangement.spacedBy(2.dp),
    ) {
        TextButton(onClick = { viewModel.beginPerfTrial("") },
            modifier = Modifier.semantics { contentDescription = "清空并开始新一轮测量" }) {
            Text("RESET", color = Color.White, fontSize = 11.sp)
        }
        TextButton(enabled = enabled, onClick = { viewModel.submitFixedFive() }) {
            Text("FIXED M5", color = if (enabled) Color(0xFF00B0FF) else Color.Gray,
                fontSize = 11.sp, fontWeight = FontWeight.Bold)
        }
    }
}
