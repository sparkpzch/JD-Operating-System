#![no_std]
#![no_main]

use core::panic::PanicInfo;

// This represents the framebuffer address in the Host Emulator's memory map
const FB_START: *mut u32 = 0x100000 as *mut u32;

// The entry point for our bare-metal OS
#[no_mangle]
pub extern "C" fn _start() -> ! {
    // Draw a green pixel (ARGB: 0x00FF00) to the first position of the screen
    unsafe {
        *FB_START = 0x00_00_FF_00;
    }

    // Halt loop
    loop {}
}

// Custom panic handler required for #![no_std]
#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    loop {}
}
