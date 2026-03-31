sed -i '' 's/ns_window.setFrame_display_(new_rect, 0);/ns_window.setFrame_display_(new_rect, false);/g' winit-patch/src/platform_impl/macos/util/async.rs
sed -i '' 's/is_zoomed != 0/is_zoomed/g' winit-patch/src/platform_impl/macos/window.rs
sed -i '' 's/window.setFrame_display_(current_rect, 0)/window.setFrame_display_(current_rect, false)/g' winit-patch/src/platform_impl/macos/window.rs
